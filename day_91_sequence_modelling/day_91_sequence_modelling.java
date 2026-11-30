import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;
import java.util.stream.Collectors;

/*
 * Sequence Modeling
 *
 * Enterprise-oriented temporal data and sequence processing.
 *
 * Features:
 * - Immutable observation records
 * - Temporal event validation
 * - Dataset partitioning
 * - Sliding-window processing
 * - Sequence vocabulary management
 * - Recurrent encoder-decoder inference
 * - Teacher forcing
 * - Greedy decoding
 * - Temporal feature extraction
 * - Numerical forecasting
 * - Evaluation and service-layer validation
 *
 * Java 17
 *
 * Compile:
 * javac SequenceModeling.java
 *
 * Run:
 * java SequenceModeling
 */

public class SequenceModeling {

    enum DatasetRole {
        TRAINING,
        VALIDATION,
        TESTING
    }

    enum SequenceStatus {
        RECEIVED,
        VALIDATED,
        PROCESSED,
        FAILED
    }

    static class SequenceException extends RuntimeException {
        public SequenceException(String message) {
            super(message);
        }
    }

    record Observation(
        long id,
        long timestamp,
        double value
    ) {
        Observation {
            if (id < 0 || timestamp < 0 ||
                !Double.isFinite(value)) {
                throw new SequenceException(
                    "Invalid temporal observation."
                );
            }
        }
    }

    record Window(
        List<Double> input,
        List<Double> target
    ) {
        Window {
            input = List.copyOf(input);
            target = List.copyOf(target);
        }
    }

    record DatasetPartition(
        List<Observation> training,
        List<Observation> validation,
        List<Observation> testing
    ) {
        DatasetPartition {
            training = List.copyOf(training);
            validation = List.copyOf(validation);
            testing = List.copyOf(testing);
        }
    }

    record ForecastResult(
        List<Double> predictions,
        double meanAbsoluteError
    ) {
        ForecastResult {
            predictions = List.copyOf(predictions);
        }
    }

    record TemporalFeatures(
        double mean,
        double variance,
        double minimum,
        double maximum,
        double trend
    ) {}

    static class TemporalRepository {
        private final List<Observation> observations =
            new ArrayList<>();

        private long lastTimestamp = -1;

        public synchronized void append(Observation observation) {
            Objects.requireNonNull(observation);

            if (observation.timestamp() <= lastTimestamp) {
                throw new SequenceException(
                    "Event timestamp must increase."
                );
            }

            observations.add(observation);
            lastTimestamp = observation.timestamp();
        }

        public synchronized List<Observation> findAll() {
            return List.copyOf(observations);
        }

        public synchronized Optional<Observation> findById(long id) {
            return observations.stream()
                .filter(item -> item.id() == id)
                .findFirst();
        }

        public synchronized List<Observation> findRange(
            long startTimestamp,
            long endTimestamp
        ) {
            if (startTimestamp > endTimestamp) {
                throw new SequenceException(
                    "Invalid temporal range."
                );
            }

            return observations.stream()
                .filter(item ->
                    item.timestamp() >= startTimestamp &&
                    item.timestamp() <= endTimestamp
                )
                .collect(Collectors.toUnmodifiableList());
        }
    }

    static class DatasetService {

        public List<Window> createWindows(
            List<Observation> observations,
            int windowSize,
            int horizon
        ) {

            if (windowSize <= 0 || horizon <= 0) {
                throw new SequenceException(
                    "Window size and horizon must be positive."
                );
            }

            if (observations.size() <
                windowSize + horizon) {
                throw new SequenceException(
                    "Insufficient observations."
                );
            }

            List<Window> windows = new ArrayList<>();

            for (
                int index = 0;
                index + windowSize + horizon <= observations.size();
                index++
            ) {

                List<Double> input = new ArrayList<>();
                List<Double> target = new ArrayList<>();

                for (int i = 0; i < windowSize; i++) {
                    input.add(
                        observations.get(index + i).value()
                    );
                }

                for (int i = 0; i < horizon; i++) {
                    target.add(
                        observations.get(
                            index + windowSize + i
                        ).value()
                    );
                }

                windows.add(new Window(input, target));
            }

            return List.copyOf(windows);
        }

        public DatasetPartition split(
            List<Observation> observations,
            double trainingRatio,
            double validationRatio
        ) {

            if (trainingRatio <= 0 ||
                trainingRatio >= 1 ||
                validationRatio < 0 ||
                trainingRatio + validationRatio >= 1) {
                throw new SequenceException(
                    "Invalid chronological partition ratios."
                );
            }

            int count = observations.size();

            int trainEnd = (int) (
                count * trainingRatio
            );

            int validationEnd = trainEnd + (int) (
                count * validationRatio
            );

            if (trainEnd == 0 || validationEnd >= count) {
                throw new SequenceException(
                    "Dataset cannot support requested partitions."
                );
            }

            return new DatasetPartition(
                observations.subList(0, trainEnd),
                observations.subList(trainEnd, validationEnd),
                observations.subList(validationEnd, count)
            );
        }
    }

    static class Vocabulary {
        private static final List<String> SPECIAL_TOKENS =
            List.of("<PAD>", "<SOS>", "<EOS>", "<UNK>");

        private final List<String> tokens =
            new ArrayList<>(SPECIAL_TOKENS);

        private final Map<String, Integer> tokenIndices =
            new HashMap<>();

        Vocabulary() {
            for (int i = 0; i < tokens.size(); i++) {
                tokenIndices.put(tokens.get(i), i);
            }
        }

        public void fit(List<List<String>> sequences) {
            for (List<String> sequence : sequences) {
                for (String token : sequence) {
                    if (token == null || token.isBlank()) {
                        throw new SequenceException(
                            "Invalid sequence token."
                        );
                    }

                    if (!tokenIndices.containsKey(token)) {
                        int id = tokens.size();

                        tokens.add(token);
                        tokenIndices.put(token, id);
                    }
                }
            }
        }

        public List<Integer> encode(List<String> sequence) {
            return sequence.stream()
                .map(token -> tokenIndices.getOrDefault(
                    token,
                    tokenIndices.get("<UNK>")
                ))
                .toList();
        }

        public List<String> decode(List<Integer> identifiers) {
            List<String> result = new ArrayList<>();

            for (int id : identifiers) {
                if (id < 0 || id >= tokens.size()) {
                    throw new SequenceException(
                        "Invalid token identifier."
                    );
                }

                String token = tokens.get(id);

                if (token.equals("<EOS>")) {
                    break;
                }

                if (!token.equals("<PAD>") &&
                    !token.equals("<SOS>")) {
                    result.add(token);
                }
            }

            return List.copyOf(result);
        }

        public int size() {
            return tokens.size();
        }
    }

    static class RecurrentCell {
        private final int inputSize;
        private final int hiddenSize;

        private final double[][] inputWeights;
        private final double[][] recurrentWeights;
        private final double[] bias;

        RecurrentCell(
            int inputSize,
            int hiddenSize,
            long seed
        ) {

            if (inputSize <= 0 || hiddenSize <= 0) {
                throw new SequenceException(
                    "Invalid recurrent dimensions."
                );
            }

            this.inputSize = inputSize;
            this.hiddenSize = hiddenSize;

            inputWeights = new double[hiddenSize][inputSize];
            recurrentWeights = new double[hiddenSize][hiddenSize];
            bias = new double[hiddenSize];

            java.util.Random random =
                new java.util.Random(seed);

            for (int i = 0; i < hiddenSize; i++) {
                for (int j = 0; j < inputSize; j++) {
                    inputWeights[i][j] =
                        random.nextDouble() * 0.4 - 0.2;
                }

                for (int j = 0; j < hiddenSize; j++) {
                    recurrentWeights[i][j] =
                        random.nextDouble() * 0.4 - 0.2;
                }
            }
        }

        double[] forward(
            double[] input,
            double[] previous
        ) {

            if (input.length != inputSize ||
                previous.length != hiddenSize) {
                throw new SequenceException(
                    "Recurrent dimension mismatch."
                );
            }

            double[] output = new double[hiddenSize];

            for (int i = 0; i < hiddenSize; i++) {
                double activation = bias[i];

                for (int j = 0; j < inputSize; j++) {
                    activation +=
                        inputWeights[i][j] * input[j];
                }

                for (int j = 0; j < hiddenSize; j++) {
                    activation +=
                        recurrentWeights[i][j] * previous[j];
                }

                output[i] = Math.tanh(activation);
            }

            return output;
        }
    }

    static class SequenceToSequenceModel {

        private final int vocabularySize;
        private final int embeddingSize;
        private final int hiddenSize;

        private final double[][] embeddings;
        private final double[][] outputWeights;
        private final double[] outputBias;

        private final RecurrentCell encoder;
        private final RecurrentCell decoder;

        SequenceToSequenceModel(
            int vocabularySize,
            int embeddingSize,
            int hiddenSize
        ) {

            if (vocabularySize < 4) {
                throw new SequenceException(
                    "Vocabulary requires special tokens."
                );
            }

            this.vocabularySize = vocabularySize;
            this.embeddingSize = embeddingSize;
            this.hiddenSize = hiddenSize;

            embeddings = new double[vocabularySize][embeddingSize];
            outputWeights = new double[vocabularySize][hiddenSize];
            outputBias = new double[vocabularySize];

            java.util.Random random =
                new java.util.Random(42);

            for (int i = 0; i < vocabularySize; i++) {
                for (int j = 0; j < embeddingSize; j++) {
                    embeddings[i][j] =
                        random.nextDouble() * 0.4 - 0.2;
                }

                for (int j = 0; j < hiddenSize; j++) {
                    outputWeights[i][j] =
                        random.nextDouble() * 0.4 - 0.2;
                }
            }

            encoder = new RecurrentCell(
                embeddingSize,
                hiddenSize,
                100
            );

            decoder = new RecurrentCell(
                embeddingSize,
                hiddenSize,
                101
            );
        }

        private double[] embedding(int token) {
            if (token < 0 || token >= vocabularySize) {
                throw new SequenceException(
                    "Token outside vocabulary."
                );
            }

            return embeddings[token];
        }

        public double[] encode(List<Integer> source) {
            if (source.isEmpty()) {
                throw new SequenceException(
                    "Source sequence cannot be empty."
                );
            }

            double[] hidden = new double[hiddenSize];

            for (int token : source) {
                hidden = encoder.forward(
                    embedding(token),
                    hidden
                );
            }

            return hidden;
        }

        private double[] softmax(double[] logits) {
            double maximum = java.util.Arrays.stream(logits)
                .max()
                .orElseThrow();

            double[] probabilities =
                new double[logits.length];

            double total = 0;

            for (int i = 0; i < logits.length; i++) {
                probabilities[i] =
                    Math.exp(logits[i] - maximum);

                total += probabilities[i];
            }

            for (int i = 0; i < probabilities.length; i++) {
                probabilities[i] /= total;
            }

            return probabilities;
        }

        public double[][] teacherForcedPass(
            List<Integer> source,
            List<Integer> target
        ) {

            if (target.isEmpty()) {
                throw new SequenceException(
                    "Target sequence cannot be empty."
                );
            }

            double[] hidden = encode(source);

            int previousToken = 1;

            double[][] predictions =
                new double[target.size()][];

            for (int step = 0; step < target.size(); step++) {
                int expectedToken = target.get(step);

                embedding(expectedToken);

                hidden = decoder.forward(
                    embedding(previousToken),
                    hidden
                );

                double[] logits =
                    new double[vocabularySize];

                for (int i = 0; i < vocabularySize; i++) {
                    logits[i] = outputBias[i];

                    for (int j = 0; j < hiddenSize; j++) {
                        logits[i] +=
                            outputWeights[i][j] * hidden[j];
                    }
                }

                predictions[step] = softmax(logits);

                // The correct preceding target token is used
                // in the next decoder step.
                previousToken = expectedToken;
            }

            return predictions;
        }

        public List<Integer> generate(
            List<Integer> source,
            int maximumLength
        ) {

            if (maximumLength <= 0) {
                throw new SequenceException(
                    "Invalid maximum decoding length."
                );
            }

            double[] hidden = encode(source);
            int previousToken = 1;

            List<Integer> output = new ArrayList<>();

            for (int step = 0; step < maximumLength; step++) {
                hidden = decoder.forward(
                    embedding(previousToken),
                    hidden
                );

                double[] logits =
                    new double[vocabularySize];

                for (int i = 0; i < vocabularySize; i++) {
                    logits[i] = outputBias[i];

                    for (int j = 0; j < hiddenSize; j++) {
                        logits[i] +=
                            outputWeights[i][j] * hidden[j];
                    }
                }

                double[] probabilities = softmax(logits);

                int selected = 0;

                for (int i = 1; i < probabilities.length; i++) {
                    if (probabilities[i] >
                        probabilities[selected]) {
                        selected = i;
                    }
                }

                if (selected == 2) {
                    break;
                }

                output.add(selected);
                previousToken = selected;
            }

            return List.copyOf(output);
        }
    }

    static class ForecastService {

        public List<Double> forecast(
            List<Double> history,
            int horizon,
            double alpha
        ) {

            if (history.isEmpty() || horizon <= 0) {
                throw new SequenceException(
                    "History and horizon are required."
                );
            }

            if (alpha <= 0 || alpha > 1) {
                throw new SequenceException(
                    "Alpha must be in (0, 1]."
                );
            }

            double level = history.get(0);

            for (double value : history) {
                if (!Double.isFinite(value)) {
                    throw new SequenceException(
                        "Invalid forecast observation."
                    );
                }
            }

            for (int i = 1; i < history.size(); i++) {
                level =
                    alpha * history.get(i) +
                    (1 - alpha) * level;
            }

            return Collections.nCopies(horizon, level);
        }

        public double evaluate(
            List<Double> actual,
            List<Double> predicted
        ) {

            if (actual.isEmpty() ||
                actual.size() != predicted.size()) {
                throw new SequenceException(
                    "Evaluation dimensions do not match."
                );
            }

            double total = 0;

            for (int i = 0; i < actual.size(); i++) {
                total += Math.abs(
                    actual.get(i) - predicted.get(i)
                );
            }

            return total / actual.size();
        }
    }

    static class SequenceApplicationService {

        private final TemporalRepository repository;
        private final DatasetService datasetService;

        SequenceApplicationService(
            TemporalRepository repository,
            DatasetService datasetService
        ) {
            this.repository = repository;
            this.datasetService = datasetService;
        }

        public List<Window> prepareTrainingData() {
            return datasetService.createWindows(
                repository.findAll(),
                5,
                2
            );
        }
    }

    public static void main(String[] args) {

        System.out.println("SEQUENCE MODELING");
        System.out.println("=================");

        TemporalRepository repository =
            new TemporalRepository();

        for (int i = 0; i < 40; i++) {
            repository.append(
                new Observation(
                    i,
                    i * 60L,
                    100 + 2.5 * i + Math.sin(i / 3.0) * 4
                )
            );
        }

        DatasetService datasetService =
            new DatasetService();

        SequenceApplicationService application =
            new SequenceApplicationService(
                repository,
                datasetService
            );

        System.out.println("\nSliding-window processing");

        List<Window> windows =
            application.prepareTrainingData();

        System.out.println("Windows: " + windows.size());

        System.out.println("First input: " +
            windows.get(0).input());

        System.out.println("First target: " +
            windows.get(0).target());

        System.out.println("\nDataset partitioning");

        DatasetPartition partitions =
            datasetService.split(
                repository.findAll(),
                0.7,
                0.15
            );

        System.out.println(
            "Training: " + partitions.training().size()
        );

        System.out.println(
            "Validation: " + partitions.validation().size()
        );

        System.out.println(
            "Testing: " + partitions.testing().size()
        );

        System.out.println("\nVocabulary processing");

        Vocabulary vocabulary = new Vocabulary();

        vocabulary.fit(List.of(
            List.of("sensor", "detects", "motion"),
            List.of("system", "records", "events"),
            List.of("motion", "detected"),
            List.of("events", "recorded")
        ));

        List<Integer> source = vocabulary.encode(
            List.of("sensor", "detects", "motion")
        );

        List<Integer> target = vocabulary.encode(
            List.of("motion", "detected")
        );

        SequenceToSequenceModel model =
            new SequenceToSequenceModel(
                vocabulary.size(),
                8,
                12
            );

        double[][] teacherResults =
            model.teacherForcedPass(source, target);

        List<Integer> generated =
            model.generate(source, 5);

        System.out.println(
            "Decoder steps: " + teacherResults.length
        );

        System.out.println(
            "Generated tokens: " + vocabulary.decode(generated)
        );

        System.out.println("\nNumerical forecasting");

        List<Double> history = repository.findAll()
            .subList(0, 30)
            .stream()
            .map(Observation::value)
            .toList();

        ForecastService forecastService =
            new ForecastService();

        List<Double> predictions =
            forecastService.forecast(history, 5, 0.4);

        List<Double> actual = repository.findAll()
            .subList(30, 35)
            .stream()
            .map(Observation::value)
            .toList();

        ForecastResult evaluation = new ForecastResult(
            predictions,
            forecastService.evaluate(actual, predictions)
        );

        System.out.println(
            "Predictions: " + evaluation.predictions()
        );

        System.out.printf(
            "MAE: %.4f%n",
            evaluation.meanAbsoluteError()
        );

        System.out.println("\nRepository validation");

        try {
            repository.append(
                new Observation(50, 10, 25.0)
            );
        } catch (SequenceException exception) {
            System.out.println(
                "Expected failure: " + exception.getMessage()
            );
        }

        System.out.println("\nExecution completed.");
    }
}
