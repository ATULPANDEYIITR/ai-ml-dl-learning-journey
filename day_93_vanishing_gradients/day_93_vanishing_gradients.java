import java.util.ArrayList;
import java.util.EnumMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;

/*
 * Enterprise RNN Training Stability and Governance System.
 *
 * Java 17.
 *
 * Models:
 * - Recurrent neural network training.
 * - Backpropagation through time.
 * - Gradient diagnostics.
 * - Clipping policies.
 * - Numerical validation.
 * - Training update authorization.
 * - Experiment monitoring.
 *
 * Compile:
 * javac RNNStabilityEnterprise.java
 *
 * Execute:
 * java RNNStabilityEnterprise
 */

public class RNNStabilityEnterprise {

    enum GradientState {
        VANISHING,
        STABLE,
        EXPLODING,
        INVALID
    }

    enum TrainingStatus {
        ACCEPTED,
        CLIPPED,
        REJECTED
    }

    record TrainingPolicy(
        double vanishingThreshold,
        double explodingThreshold,
        double clippingThreshold,
        double learningRate,
        int maximumSequenceLength
    ) {
        TrainingPolicy {
            if (
                !Double.isFinite(vanishingThreshold)
                || !Double.isFinite(explodingThreshold)
                || !Double.isFinite(clippingThreshold)
                || !Double.isFinite(learningRate)
            ) {
                throw new IllegalArgumentException(
                    "Policy parameters must be finite."
                );
            }

            if (
                vanishingThreshold <= 0
                || explodingThreshold <= vanishingThreshold
                || clippingThreshold <= 0
                || learningRate <= 0
                || maximumSequenceLength <= 0
            ) {
                throw new IllegalArgumentException(
                    "Invalid training policy."
                );
            }
        }
    }

    record NetworkParameters(
        double inputWeight,
        double recurrentWeight,
        double bias
    ) {
        NetworkParameters {
            requireFinite(inputWeight, "Input weight");
            requireFinite(recurrentWeight, "Recurrent weight");
            requireFinite(bias, "Bias");
        }
    }

    record RecurrentStep(
        double input,
        double previousState,
        double state,
        double derivative
    ) {}

    record GradientVector(
        double inputWeight,
        double recurrentWeight,
        double bias
    ) {
        GradientVector {
            requireFinite(inputWeight, "Input gradient");
            requireFinite(recurrentWeight, "Recurrent gradient");
            requireFinite(bias, "Bias gradient");
        }

        double norm() {
            return Math.hypot(
                Math.hypot(inputWeight, recurrentWeight),
                bias
            );
        }

        GradientVector scale(double factor) {
            requireFinite(factor, "Gradient scale");

            return new GradientVector(
                inputWeight * factor,
                recurrentWeight * factor,
                bias * factor
            );
        }
    }

    record GradientDiagnostic(
        double norm,
        GradientState state
    ) {}

    record TrainingResult(
        int epoch,
        double loss,
        GradientDiagnostic diagnostic,
        TrainingStatus status,
        NetworkParameters parameters
    ) {}

    static void requireFinite(double value, String name) {
        if (!Double.isFinite(value)) {
            throw new IllegalArgumentException(
                name + " must be finite."
            );
        }
    }

    interface GradientPolicy {
        GradientDiagnostic evaluate(
            GradientVector gradients,
            TrainingPolicy policy
        );

        GradientVector transform(
            GradientVector gradients,
            TrainingPolicy policy
        );
    }

    static final class StandardGradientPolicy
        implements GradientPolicy {

        @Override
        public GradientDiagnostic evaluate(
            GradientVector gradients,
            TrainingPolicy policy
        ) {
            double norm = gradients.norm();

            GradientState state;

            if (norm < policy.vanishingThreshold()) {
                state = GradientState.VANISHING;
            } else if (norm > policy.explodingThreshold()) {
                state = GradientState.EXPLODING;
            } else {
                state = GradientState.STABLE;
            }

            return new GradientDiagnostic(norm, state);
        }

        @Override
        public GradientVector transform(
            GradientVector gradients,
            TrainingPolicy policy
        ) {
            double norm = gradients.norm();

            if (norm <= policy.clippingThreshold()) {
                return gradients;
            }

            return gradients.scale(
                policy.clippingThreshold() / norm
            );
        }
    }

    static final class RecurrentNetwork {

        private final TrainingPolicy policy;
        private final GradientPolicy gradientPolicy;

        private NetworkParameters parameters;
        private List<RecurrentStep> cachedSteps = List.of();

        RecurrentNetwork(
            NetworkParameters initialParameters,
            TrainingPolicy policy,
            GradientPolicy gradientPolicy
        ) {
            this.parameters = Objects.requireNonNull(
                initialParameters
            );

            this.policy = Objects.requireNonNull(policy);

            this.gradientPolicy = Objects.requireNonNull(
                gradientPolicy
            );
        }

        double forward(double[] inputs) {
            Objects.requireNonNull(inputs);

            if (
                inputs.length == 0
                || inputs.length > policy.maximumSequenceLength()
            ) {
                throw new IllegalArgumentException(
                    "Invalid sequence length."
                );
            }

            List<RecurrentStep> steps =
                new ArrayList<>(inputs.length);

            double state = 0.0;

            for (double input : inputs) {
                requireFinite(input, "Input");

                double previous = state;

                double z =
                    parameters.inputWeight() * input
                    + parameters.recurrentWeight() * previous
                    + parameters.bias();

                state = Math.tanh(z);

                double derivative = 1.0 - state * state;

                steps.add(new RecurrentStep(
                    input,
                    previous,
                    state,
                    derivative
                ));
            }

            cachedSteps = List.copyOf(steps);

            return state;
        }

        GradientVector backward(double target) {
            requireFinite(target, "Target");

            if (cachedSteps.isEmpty()) {
                throw new IllegalStateException(
                    "Forward propagation is required."
                );
            }

            double delta =
                cachedSteps.get(cachedSteps.size() - 1).state()
                - target;

            double gradInput = 0;
            double gradRecurrent = 0;
            double gradBias = 0;

            for (
                int i = cachedSteps.size() - 1;
                i >= 0;
                i--
            ) {
                RecurrentStep step = cachedSteps.get(i);

                delta *= step.derivative();

                gradInput += delta * step.input();

                gradRecurrent +=
                    delta * step.previousState();

                gradBias += delta;

                delta *= parameters.recurrentWeight();
            }

            return new GradientVector(
                gradInput,
                gradRecurrent,
                gradBias
            );
        }

        TrainingResult train(
            int epoch,
            double[] inputs,
            double target
        ) {
            if (epoch <= 0) {
                throw new IllegalArgumentException(
                    "Epoch must be positive."
                );
            }

            requireFinite(target, "Target");

            double prediction = forward(inputs);

            double error = prediction - target;
            double loss = 0.5 * error * error;

            GradientVector gradients = backward(target);

            GradientDiagnostic diagnostic =
                gradientPolicy.evaluate(gradients, policy);

            if (diagnostic.state() == GradientState.INVALID) {
                return new TrainingResult(
                    epoch,
                    loss,
                    diagnostic,
                    TrainingStatus.REJECTED,
                    parameters
                );
            }

            GradientVector safeGradients =
                gradientPolicy.transform(gradients, policy);

            boolean clipped =
                diagnostic.norm() > policy.clippingThreshold();

            NetworkParameters candidate =
                new NetworkParameters(
                    parameters.inputWeight()
                        - policy.learningRate()
                        * safeGradients.inputWeight(),

                    parameters.recurrentWeight()
                        - policy.learningRate()
                        * safeGradients.recurrentWeight(),

                    parameters.bias()
                        - policy.learningRate()
                        * safeGradients.bias()
                );

            // Atomic parameter replacement after validation.
            parameters = candidate;

            return new TrainingResult(
                epoch,
                loss,
                diagnostic,
                clipped
                    ? TrainingStatus.CLIPPED
                    : TrainingStatus.ACCEPTED,
                parameters
            );
        }

        NetworkParameters getParameters() {
            return parameters;
        }
    }

    static final class ExperimentService {

        private final Map<GradientState, Integer> stateCounts =
            new EnumMap<>(GradientState.class);

        private final List<TrainingResult> results =
            new ArrayList<>();

        void record(TrainingResult result) {
            Objects.requireNonNull(result);

            results.add(result);

            stateCounts.merge(
                result.diagnostic().state(),
                1,
                Integer::sum
            );
        }

        void report() {
            System.out.println("\nEXPERIMENT REPORT");

            System.out.println("Total epochs: " + results.size());

            for (GradientState state : GradientState.values()) {
                System.out.println(
                    state + ": "
                    + stateCounts.getOrDefault(state, 0)
                );
            }

            if (!results.isEmpty()) {
                double averageLoss = results.stream()
                    .mapToDouble(TrainingResult::loss)
                    .average()
                    .orElse(0);

                System.out.printf(
                    "Average loss: %.8f%n",
                    averageLoss
                );
            }
        }
    }

    static double recurrentGradientProduct(
        double recurrentWeight,
        int sequenceLength,
        double derivative
    ) {
        requireFinite(recurrentWeight, "Recurrent weight");
        requireFinite(derivative, "Derivative");

        if (sequenceLength < 0) {
            throw new IllegalArgumentException(
                "Sequence length cannot be negative."
            );
        }

        if (derivative < 0 || derivative > 1) {
            throw new IllegalArgumentException(
                "Derivative must be in [0, 1]."
            );
        }

        double factor = Math.abs(
            recurrentWeight * derivative
        );

        if (factor == 0 && sequenceLength > 0) {
            return 0;
        }

        double exponent =
            sequenceLength * Math.log(factor == 0 ? 1 : factor);

        if (exponent > Math.log(Double.MAX_VALUE)) {
            return Double.POSITIVE_INFINITY;
        }

        if (exponent < Math.log(Double.MIN_VALUE)) {
            return 0;
        }

        return factor == 0
            ? 1
            : Math.exp(exponent);
    }

    static void runAssertions() {
        assert recurrentGradientProduct(0.5, 20, 1.0) < 1e-5;

        assert recurrentGradientProduct(1.5, 20, 1.0) > 10;

        assert Math.abs(
            recurrentGradientProduct(1.0, 20, 1.0) - 1.0
        ) < 1e-10;

        TrainingPolicy policy = new TrainingPolicy(
            1e-5,
            10,
            0.1,
            0.01,
            1000
        );

        GradientPolicy gradientPolicy =
            new StandardGradientPolicy();

        RecurrentNetwork network = new RecurrentNetwork(
            new NetworkParameters(0.5, 0.85, 0),
            policy,
            gradientPolicy
        );

        network.forward(new double[]{0.2, 0.4, 0.1});

        GradientVector gradients = network.backward(0.8);

        GradientVector clipped =
            gradientPolicy.transform(gradients, policy);

        assert clipped.norm() <= 0.100000001;
    }

    public static void main(String[] args) {
        try {
            runAssertions();

            TrainingPolicy policy = new TrainingPolicy(
                1e-5,
                10,
                0.5,
                0.01,
                10000
            );

            RecurrentNetwork network = new RecurrentNetwork(
                new NetworkParameters(0.4, 0.85, 0),
                policy,
                new StandardGradientPolicy()
            );

            ExperimentService experiment =
                new ExperimentService();

            double[] sequence = {
                0.2, 0.4, 0.1, 0.3, -0.2,
                0.1, 0.5, -0.3, 0.2, 0.4
            };

            System.out.println(
                "RNN TRAINING STABILITY MANAGEMENT"
            );

            for (int epoch = 1; epoch <= 10; epoch++) {
                double target =
                    epoch % 2 == 0 ? -0.5 : 0.5;

                TrainingResult result =
                    network.train(epoch, sequence, target);

                experiment.record(result);

                System.out.printf(
                    "Epoch %d | Loss %.7f | Gradient %.5e"
                    + " | State %s | Update %s%n",
                    epoch,
                    result.loss(),
                    result.diagnostic().norm(),
                    result.diagnostic().state(),
                    result.status()
                );
            }

            experiment.report();

            System.out.println("\nRECURRENT GRADIENT ANALYSIS");

            for (double weight : new double[]{
                0.5, 0.9, 1.0, 1.1, 1.5
            }) {
                for (int length : new int[]{
                    5, 10, 20, 50, 100
                }) {
                    double magnitude =
                        recurrentGradientProduct(
                            weight,
                            length,
                            1.0
                        );

                    System.out.printf(
                        "Weight %.2f | Length %3d | "
                        + "Magnitude %.5e%n",
                        weight,
                        length,
                        magnitude
                    );
                }
            }

            System.out.println(
                "\nFinal parameters: "
                + network.getParameters()
            );

            System.out.println("All assertions passed.");

        } catch (Exception exception) {
            System.err.println(
                "Training system failure: "
                + exception.getMessage()
            );

            System.exit(1);
        }
    }
}
