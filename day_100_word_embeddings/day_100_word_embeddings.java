import java.util.*;
import java.util.regex.Pattern;
import java.util.stream.Collectors;

/**
 * Word Embeddings Enterprise Processing System.
 *
 * Java 17 implementation of:
 * - Corpus normalization and vocabulary management
 * - CBOW and Skip-Gram training datasets
 * - GloVe weighted co-occurrence optimization
 * - Context-dependent self-attention representations
 * - Validation, service boundaries and evaluation
 *
 * Compile: javac WordEmbeddingEnterprise.java
 * Run: java WordEmbeddingEnterprise
 */
public class WordEmbeddingEnterprise {

    enum Architecture {
        CBOW,
        SKIP_GRAM,
        GLOVE,
        CONTEXTUAL
    }

    enum PipelineState {
        CREATED,
        VALIDATED,
        VOCABULARY_BUILT,
        TRAINING,
        COMPLETED,
        FAILED
    }

    record TrainingPolicy(
        int dimension,
        int windowSize,
        int epochs,
        double learningRate,
        double alpha,
        double xMax,
        long seed
    ) {
        TrainingPolicy {
            if (dimension < 2 || windowSize < 1 ||
                epochs < 1 || learningRate <= 0 ||
                alpha <= 0 || alpha > 1 || xMax <= 0) {
                throw new IllegalArgumentException(
                    "Invalid training policy."
                );
            }
        }
    }

    record TokenPair(int center, int context) {}

    record Cooccurrence(TokenPair pair, double count) {
        Cooccurrence {
            if (pair == null || !Double.isFinite(count) || count <= 0) {
                throw new IllegalArgumentException(
                    "Invalid co-occurrence record."
                );
            }
        }
    }

    record TrainingExample(List<Integer> context, int target) {
        TrainingExample {
            context = List.copyOf(context);

            if (context.isEmpty() || target < 0 ||
                context.stream().anyMatch(id -> id < 0)) {
                throw new IllegalArgumentException(
                    "Invalid training example."
                );
            }
        }
    }

    record EvaluationResult(
        String word,
        List<String> nearestWords,
        List<Double> similarities
    ) {
        EvaluationResult {
            nearestWords = List.copyOf(nearestWords);
            similarities = List.copyOf(similarities);
        }
    }

    static class CorpusService {

        private static final Pattern TOKEN_PATTERN =
            Pattern.compile("[a-z]+(?:'[a-z]+)?");

        private final List<String> documents;
        private final Map<String, Integer> frequencies =
            new HashMap<>();

        private final Map<String, Integer> wordToId =
            new LinkedHashMap<>();

        private final List<String> idToWord =
            new ArrayList<>();

        private final List<List<Integer>> sentences =
            new ArrayList<>();

        CorpusService(List<String> documents) {
            if (documents == null || documents.isEmpty()) {
                throw new IllegalArgumentException(
                    "Corpus cannot be empty."
                );
            }

            this.documents = List.copyOf(documents);

            for (String document : documents) {
                if (document == null || document.isBlank()) {
                    throw new IllegalArgumentException(
                        "Empty document encountered."
                    );
                }

                for (String token : tokenize(document)) {
                    frequencies.merge(token, 1, Integer::sum);
                }
            }
        }

        private List<String> tokenize(String document) {
            return TOKEN_PATTERN.matcher(document.toLowerCase())
                .results()
                .map(match -> match.group())
                .toList();
        }

        void buildVocabulary(int minimumFrequency) {
            if (minimumFrequency < 1) {
                throw new IllegalArgumentException(
                    "Minimum frequency must be positive."
                );
            }

            idToWord.clear();
            wordToId.clear();
            sentences.clear();

            idToWord.addAll(
                frequencies.entrySet().stream()
                    .filter(entry ->
                        entry.getValue() >= minimumFrequency
                    )
                    .map(Map.Entry::getKey)
                    .sorted()
                    .toList()
            );

            for (int i = 0; i < idToWord.size(); i++) {
                wordToId.put(idToWord.get(i), i);
            }

            if (idToWord.size() < 2) {
                throw new IllegalStateException(
                    "Vocabulary requires at least two words."
                );
            }

            for (String document : documents) {
                List<Integer> encoded = tokenize(document).stream()
                    .filter(wordToId::containsKey)
                    .map(wordToId::get)
                    .toList();

                if (!encoded.isEmpty()) {
                    sentences.add(encoded);
                }
            }
        }

        int vocabularySize() {
            return idToWord.size();
        }

        String word(int id) {
            return idToWord.get(id);
        }

        int id(String word) {
            Integer result = wordToId.get(word);

            if (result == null) {
                throw new IllegalArgumentException(
                    "Unknown word: " + word
                );
            }

            return result;
        }

        List<List<Integer>> sentences() {
            return sentences.stream()
                .map(List::copyOf)
                .toList();
        }

        List<String> vocabulary() {
            return List.copyOf(idToWord);
        }
    }

    static class CooccurrenceService {

        Map<TokenPair, Double> build(
            List<List<Integer>> sentences,
            int windowSize
        ) {
            if (windowSize < 1) {
                throw new IllegalArgumentException(
                    "Invalid window size."
                );
            }

            Map<TokenPair, Double> matrix = new HashMap<>();

            for (List<Integer> sentence : sentences) {
                for (int i = 0; i < sentence.size(); i++) {
                    int start = Math.max(0, i - windowSize);
                    int end = Math.min(
                        sentence.size(), i + windowSize + 1
                    );

                    for (int j = start; j < end; j++) {
                        if (i == j) continue;

                        TokenPair pair = new TokenPair(
                            sentence.get(i), sentence.get(j)
                        );

                        double contribution =
                            1.0 / Math.abs(i - j);

                        matrix.merge(
                            pair, contribution, Double::sum
                        );
                    }
                }
            }

            if (matrix.isEmpty()) {
                throw new IllegalStateException(
                    "No co-occurrence pairs were generated."
                );
            }

            return Collections.unmodifiableMap(matrix);
        }

        List<TrainingExample> generateExamples(
            List<List<Integer>> sentences,
            int window,
            Architecture architecture
        ) {
            if (architecture != Architecture.CBOW &&
                architecture != Architecture.SKIP_GRAM) {
                throw new IllegalArgumentException(
                    "Invalid Word2Vec architecture."
                );
            }

            List<TrainingExample> examples = new ArrayList<>();

            for (List<Integer> sentence : sentences) {
                for (int i = 0; i < sentence.size(); i++) {
                    List<Integer> context = new ArrayList<>();

                    for (int j = Math.max(0, i - window);
                         j < Math.min(sentence.size(), i + window + 1);
                         j++) {
                        if (i != j) {
                            context.add(sentence.get(j));
                        }
                    }

                    if (context.isEmpty()) continue;

                    if (architecture == Architecture.CBOW) {
                        examples.add(
                            new TrainingExample(context, sentence.get(i))
                        );
                    } else {
                        for (int target : context) {
                            examples.add(
                                new TrainingExample(
                                    List.of(sentence.get(i)), target
                                )
                            );
                        }
                    }
                }
            }

            return List.copyOf(examples);
        }
    }

    static class GloveService {

        private final TrainingPolicy policy;
        private final Random random;

        private final double[][] words;
        private final double[][] contexts;

        private final double[] wordBias;
        private final double[] contextBias;

        GloveService(int vocabularySize, TrainingPolicy policy) {
            this.policy = policy;
            this.random = new Random(policy.seed());

            if (vocabularySize < 2) {
                throw new IllegalArgumentException(
                    "Vocabulary too small."
                );
            }

            words = new double[vocabularySize][policy.dimension()];
            contexts = new double[vocabularySize][policy.dimension()];

            wordBias = new double[vocabularySize];
            contextBias = new double[vocabularySize];

            initialize(words);
            initialize(contexts);
        }

        private void initialize(double[][] matrix) {
            for (double[] row : matrix) {
                for (int d = 0; d < row.length; d++) {
                    row[d] = random.nextDouble() * 0.2 - 0.1;
                }
            }
        }

        private double dot(double[] first, double[] second) {
            double result = 0;

            for (int d = 0; d < first.length; d++) {
                result += first[d] * second[d];
            }

            return result;
        }

        double[][] train(Map<TokenPair, Double> matrix) {
            if (matrix == null || matrix.isEmpty()) {
                throw new IllegalArgumentException(
                    "Training matrix cannot be empty."
                );
            }

            List<Cooccurrence> entries = matrix.entrySet().stream()
                .map(entry -> new Cooccurrence(
                    entry.getKey(), entry.getValue()
                ))
                .collect(Collectors.toCollection(ArrayList::new));

            for (int epoch = 0; epoch < policy.epochs(); epoch++) {
                Collections.shuffle(entries, random);

                double totalLoss = 0;

                for (Cooccurrence entry : entries) {
                    int i = entry.pair().center();
                    int j = entry.pair().context();
                    double count = entry.count();

                    if (i >= words.length || j >= contexts.length) {
                        throw new IllegalArgumentException(
                            "Invalid vocabulary index."
                        );
                    }

                    double[] first = words[i];
                    double[] second = contexts[j];

                    double prediction =
                        dot(first, second) +
                        wordBias[i] + contextBias[j];

                    double weight = Math.pow(
                        Math.min(1.0, count / policy.xMax()),
                        policy.alpha()
                    );

                    double error =
                        weight * (prediction - Math.log(count));

                    totalLoss += error * error;

                    // Preserve old values during simultaneous gradient updates.
                    double[] oldFirst = first.clone();
                    double[] oldSecond = second.clone();

                    for (int d = 0; d < policy.dimension(); d++) {
                        first[d] -= policy.learningRate()
                            * error * oldSecond[d];

                        second[d] -= policy.learningRate()
                            * error * oldFirst[d];
                    }

                    wordBias[i] -= policy.learningRate() * error;
                    contextBias[j] -= policy.learningRate() * error;
                }

                if ((epoch + 1) % 20 == 0) {
                    System.out.printf(
                        "GloVe epoch %d, weighted error %.6f%n",
                        epoch + 1, totalLoss / entries.size()
                    );
                }
            }

            double[][] combined =
                new double[words.length][policy.dimension()];

            for (int i = 0; i < words.length; i++) {
                for (int d = 0; d < policy.dimension(); d++) {
                    combined[i][d] =
                        words[i][d] + contexts[i][d];
                }
            }

            return combined;
        }
    }

    static class ContextualService {

        double[][] encode(
            double[][] embeddings,
            List<Integer> tokens
        ) {
            if (embeddings == null || embeddings.length == 0 ||
                tokens == null || tokens.isEmpty()) {
                throw new IllegalArgumentException(
                    "Embeddings and tokens are required."
                );
            }

            int dimension = embeddings[0].length;

            for (double[] vector : embeddings) {
                if (vector.length != dimension) {
                    throw new IllegalArgumentException(
                        "Inconsistent embedding dimensions."
                    );
                }
            }

            for (int token : tokens) {
                if (token < 0 || token >= embeddings.length) {
                    throw new IllegalArgumentException(
                        "Invalid token index."
                    );
                }
            }

            double[][] result =
                new double[tokens.size()][dimension];

            double scale = Math.sqrt(dimension);

            for (int i = 0; i < tokens.size(); i++) {
                double[] query = embeddings[tokens.get(i)];
                double[] scores = new double[tokens.size()];

                double maximum = Double.NEGATIVE_INFINITY;

                for (int j = 0; j < tokens.size(); j++) {
                    scores[j] =
                        dot(query, embeddings[tokens.get(j)]) / scale;

                    maximum = Math.max(maximum, scores[j]);
                }

                double denominator = 0;

                for (int j = 0; j < scores.length; j++) {
                    scores[j] = Math.exp(scores[j] - maximum);
                    denominator += scores[j];
                }

                for (int j = 0; j < tokens.size(); j++) {
                    double weight = scores[j] / denominator;
                    double[] value = embeddings[tokens.get(j)];

                    for (int d = 0; d < dimension; d++) {
                        result[i][d] += weight * value[d];
                    }
                }

                // Residual connection preserves the original token signal.
                for (int d = 0; d < dimension; d++) {
                    result[i][d] += query[d];
                }
            }

            return result;
        }
    }

    static class EvaluationService {

        private double cosine(double[] first, double[] second) {
            double product = 0;
            double firstNorm = 0;
            double secondNorm = 0;

            for (int i = 0; i < first.length; i++) {
                product += first[i] * second[i];
                firstNorm += first[i] * first[i];
                secondNorm += second[i] * second[i];
            }

            double denominator = Math.sqrt(firstNorm * secondNorm);

            return denominator == 0 ? 0 : product / denominator;
        }

        EvaluationResult nearest(
            CorpusService corpus,
            double[][] embeddings,
            String word,
            int limit
        ) {
            if (limit < 1) {
                throw new IllegalArgumentException(
                    "Limit must be positive."
                );
            }

            int target = corpus.id(word);
            List<Map.Entry<String, Double>> results =
                new ArrayList<>();

            for (int i = 0; i < embeddings.length; i++) {
                if (i == target) continue;

                results.add(Map.entry(
                    corpus.word(i),
                    cosine(embeddings[target], embeddings[i])
                ));
            }

            results.sort(
                Map.Entry.<String, Double>comparingByValue()
                    .reversed()
            );

            List<Map.Entry<String, Double>> selected =
                results.stream().limit(limit).toList();

            return new EvaluationResult(
                word,
                selected.stream().map(Map.Entry::getKey).toList(),
                selected.stream().map(Map.Entry::getValue).toList()
            );
        }
    }

    static class EmbeddingPipeline {

        private PipelineState state = PipelineState.CREATED;

        private void transition(
            PipelineState expected,
            PipelineState next
        ) {
            if (state != expected) {
                throw new IllegalStateException(
                    "Invalid transition: " + state + " -> " + next
                );
            }

            state = next;
        }

        PipelineState state() {
            return state;
        }

        void execute(List<String> documents) {
            try {
                TrainingPolicy policy = new TrainingPolicy(
                    12, 2, 80, 0.025, 0.75, 100.0, 42
                );

                CorpusService corpus = new CorpusService(documents);

                transition(
                    PipelineState.CREATED,
                    PipelineState.VALIDATED
                );

                corpus.buildVocabulary(1);

                transition(
                    PipelineState.VALIDATED,
                    PipelineState.VOCABULARY_BUILT
                );

                CooccurrenceService cooccurrenceService =
                    new CooccurrenceService();

                Map<TokenPair, Double> matrix =
                    cooccurrenceService.build(
                        corpus.sentences(), policy.windowSize()
                    );

                List<TrainingExample> cbow =
                    cooccurrenceService.generateExamples(
                        corpus.sentences(),
                        policy.windowSize(),
                        Architecture.CBOW
                    );

                List<TrainingExample> skipGram =
                    cooccurrenceService.generateExamples(
                        corpus.sentences(),
                        policy.windowSize(),
                        Architecture.SKIP_GRAM
                    );

                transition(
                    PipelineState.VOCABULARY_BUILT,
                    PipelineState.TRAINING
                );

                GloveService glove =
                    new GloveService(corpus.vocabularySize(), policy);

                double[][] embeddings = glove.train(matrix);

                EvaluationService evaluator =
                    new EvaluationService();

                EvaluationResult evaluation = evaluator.nearest(
                    corpus, embeddings, "king", 5
                );

                System.out.println("\nVocabulary size: "
                    + corpus.vocabularySize());

                System.out.println("Co-occurrence entries: "
                    + matrix.size());

                System.out.println("CBOW examples: " + cbow.size());
                System.out.println("Skip-Gram examples: "
                    + skipGram.size());

                System.out.println("\nNearest words to "
                    + evaluation.word());

                for (int i = 0; i < evaluation.nearestWords().size(); i++) {
                    System.out.printf(
                        "%-15s %.4f%n",
                        evaluation.nearestWords().get(i),
                        evaluation.similarities().get(i)
                    );
                }

                double[][] contextual =
                    new ContextualService().encode(
                        embeddings, corpus.sentences().get(0)
                    );

                System.out.println("\nContextual representations:");

                List<Integer> sentence = corpus.sentences().get(0);

                for (int i = 0; i < sentence.size(); i++) {
                    System.out.println(
                        corpus.word(sentence.get(i)) + " " +
                        Arrays.toString(
                            Arrays.copyOf(contextual[i], 4)
                        )
                    );
                }

                transition(
                    PipelineState.TRAINING,
                    PipelineState.COMPLETED
                );

                System.out.println("\nPipeline state: " + state);

            } catch (RuntimeException exception) {
                state = PipelineState.FAILED;
                System.err.println(
                    "Pipeline failure: " + exception.getMessage()
                );
                throw exception;
            }
        }
    }

    public static void main(String[] args) {
        List<String> documents = List.of(
            "king queen kingdom royal power",
            "king rules the kingdom",
            "queen rules the kingdom",
            "man woman human society",
            "king man powerful leader",
            "queen woman powerful leader",
            "machine learning neural networks",
            "neural networks learn representations",
            "word embeddings capture semantic relationships",
            "language models represent contextual meaning",
            "machine learning processes language data"
        );

        EmbeddingPipeline pipeline = new EmbeddingPipeline();

        try {
            pipeline.execute(documents);
        } catch (RuntimeException exception) {
            System.err.println(
                "Execution terminated: " + exception.getMessage()
            );
            System.exit(1);
        }
    }
}
