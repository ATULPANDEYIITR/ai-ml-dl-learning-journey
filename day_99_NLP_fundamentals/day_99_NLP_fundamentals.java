import java.util.*;
import java.util.regex.*;
import java.nio.file.*;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;

public class NLPFundamentals {

    enum SpecialToken {
        PAD("<PAD>"),
        UNK("<UNK>"),
        BOS("<BOS>"),
        EOS("<EOS>");

        final String value;

        SpecialToken(String value) {
            this.value = value;
        }
    }

    record Token(String value, int position) {}

    record Prediction(String token, double probability) {}

    record ModelMetrics(
        int vocabularySize,
        int documentCount,
        double perplexity
    ) {}

    static class NLPException extends RuntimeException {
        NLPException(String message) {
            super(message);
        }

        NLPException(String message, Throwable cause) {
            super(message, cause);
        }
    }

    static class Tokenizer {
        private static final Pattern PATTERN = Pattern.compile(
            "[\\p{L}]+(?:'[\\p{L}]+)?|\\d+(?:\\.\\d+)?|[^\\w\\s]"
        );

        List<Token> tokenize(String text) {
            if (text == null) {
                throw new NLPException("Text cannot be null.");
            }

            Matcher matcher = PATTERN.matcher(text.toLowerCase(Locale.ROOT));
            List<Token> tokens = new ArrayList<>();

            int position = 0;

            while (matcher.find()) {
                tokens.add(new Token(matcher.group(), position++));
            }

            return Collections.unmodifiableList(tokens);
        }

        List<String> tokenValues(String text) {
            return tokenize(text).stream()
                .map(Token::value)
                .toList();
        }
    }

    static class Vocabulary {
        private final int maximumSize;
        private final int minimumFrequency;

        private final Map<String, Integer> tokenToId =
            new LinkedHashMap<>();

        private final List<String> idToToken =
            new ArrayList<>();

        Vocabulary(int maximumSize, int minimumFrequency) {
            if (maximumSize < 4 || minimumFrequency < 1) {
                throw new NLPException("Invalid vocabulary configuration.");
            }

            this.maximumSize = maximumSize;
            this.minimumFrequency = minimumFrequency;

            for (SpecialToken special : SpecialToken.values()) {
                tokenToId.put(special.value, idToToken.size());
                idToToken.add(special.value);
            }
        }

        void build(List<List<String>> documents) {
            Map<String, Integer> frequency = new HashMap<>();

            for (List<String> document : documents) {
                for (String token : document) {
                    frequency.merge(token, 1, Integer::sum);
                }
            }

            List<Map.Entry<String, Integer>> ordered =
                new ArrayList<>(frequency.entrySet());

            ordered.sort(
                Comparator.<Map.Entry<String, Integer>>
                    comparingInt(Map.Entry::getValue)
                    .reversed()
                    .thenComparing(Map.Entry::getKey)
            );

            for (var entry : ordered) {
                if (tokenToId.size() >= maximumSize) {
                    break;
                }

                if (entry.getValue() < minimumFrequency ||
                    tokenToId.containsKey(entry.getKey())) {
                    continue;
                }

                tokenToId.put(entry.getKey(), idToToken.size());
                idToToken.add(entry.getKey());
            }
        }

        int encode(String token) {
            return tokenToId.getOrDefault(token, 1);
        }

        List<Integer> encodeAll(List<String> tokens) {
            return tokens.stream()
                .map(this::encode)
                .toList();
        }

        String decode(int id) {
            if (id < 0 || id >= idToToken.size()) {
                throw new NLPException("Invalid token identifier.");
            }

            return idToToken.get(id);
        }

        int size() {
            return tokenToId.size();
        }

        Set<String> tokens() {
            return Collections.unmodifiableSet(tokenToId.keySet());
        }

        void save(Path path) {
            StringBuilder content = new StringBuilder();

            for (var entry : tokenToId.entrySet()) {
                content.append(entry.getValue())
                    .append('\t')
                    .append(entry.getKey().replace("\t", " "))
                    .append('\n');
            }

            try {
                Files.writeString(
                    path,
                    content.toString(),
                    StandardCharsets.UTF_8
                );
            } catch (Exception exception) {
                throw new NLPException(
                    "Unable to save vocabulary.", exception
                );
            }
        }
    }

    static class EmbeddingService {
        private final int dimensions;
        private final String seed;
        private final Map<String, double[]> cache = new HashMap<>();

        EmbeddingService(int dimensions, String seed) {
            if (dimensions < 1) {
                throw new NLPException("Invalid embedding dimension.");
            }

            this.dimensions = dimensions;
            this.seed = Objects.requireNonNull(seed);
        }

        double[] encode(String token) {
            return cache.computeIfAbsent(token, this::createVector)
                .clone();
        }

        private double[] createVector(String token) {
            try {
                MessageDigest digest = MessageDigest.getInstance("SHA-256");
                double[] vector = new double[dimensions];

                double norm = 0.0;

                for (int i = 0; i < dimensions; i++) {
                    byte[] hash = digest.digest(
                        (seed + ":" + token + ":" + i)
                            .getBytes(StandardCharsets.UTF_8)
                    );

                    long value = Integer.toUnsignedLong(
                        java.nio.ByteBuffer.wrap(hash).getInt()
                    );

                    vector[i] = 2.0 * value / 4294967295.0 - 1.0;
                    norm += vector[i] * vector[i];
                }

                norm = Math.sqrt(norm);

                for (int i = 0; i < dimensions; i++) {
                    vector[i] /= norm;
                }

                return vector;

            } catch (NoSuchAlgorithmException exception) {
                throw new NLPException("Hash algorithm unavailable.", exception);
            }
        }

        static double cosine(double[] a, double[] b) {
            if (a.length == 0 || a.length != b.length) {
                throw new NLPException("Incompatible vector dimensions.");
            }

            double dot = 0.0;
            double normA = 0.0;
            double normB = 0.0;

            for (int i = 0; i < a.length; i++) {
                dot += a[i] * b[i];
                normA += a[i] * a[i];
                normB += b[i] * b[i];
            }

            if (normA == 0.0 || normB == 0.0) {
                return 0.0;
            }

            return dot / Math.sqrt(normA * normB);
        }
    }

    interface LanguageModel {
        void train(List<List<String>> documents);

        double probability(String previous, String current);

        List<Prediction> predict(String previous, int limit);

        double perplexity(List<List<String>> documents);
    }

    static class BigramLanguageModel implements LanguageModel {
        private final Vocabulary vocabulary;
        private final double smoothing;

        private final Map<String, Map<String, Integer>> counts =
            new HashMap<>();

        private final Map<String, Integer> contexts =
            new HashMap<>();

        BigramLanguageModel(Vocabulary vocabulary, double smoothing) {
            if (smoothing <= 0) {
                throw new NLPException("Smoothing must be positive.");
            }

            this.vocabulary = vocabulary;
            this.smoothing = smoothing;
        }

        @Override
        public void train(List<List<String>> documents) {
            counts.clear();
            contexts.clear();

            for (List<String> document : documents) {
                List<String> sequence = new ArrayList<>();
                sequence.add("<BOS>");

                for (String token : document) {
                    sequence.add(
                        vocabulary.encode(token) == 1 ? "<UNK>" : token
                    );
                }

                sequence.add("<EOS>");

                for (int i = 0; i < sequence.size() - 1; i++) {
                    String previous = sequence.get(i);
                    String current = sequence.get(i + 1);

                    counts.computeIfAbsent(
                        previous, key -> new HashMap<>()
                    ).merge(current, 1, Integer::sum);

                    contexts.merge(previous, 1, Integer::sum);
                }
            }
        }

        @Override
        public double probability(String previous, String current) {
            if (vocabulary.encode(previous) == 1 &&
                !previous.equals("<UNK>")) {
                previous = "<UNK>";
            }

            if (vocabulary.encode(current) == 1 &&
                !current.equals("<UNK>")) {
                current = "<UNK>";
            }

            int count = counts
                .getOrDefault(previous, Collections.emptyMap())
                .getOrDefault(current, 0);

            int total = contexts.getOrDefault(previous, 0);

            return (count + smoothing) /
                (total + smoothing * vocabulary.size());
        }

        @Override
        public List<Prediction> predict(String previous, int limit) {
            if (limit < 1) {
                throw new NLPException("Prediction limit must be positive.");
            }

            return vocabulary.tokens().stream()
                .filter(token -> !token.equals("<PAD>"))
                .map(token -> new Prediction(
                    token,
                    probability(previous, token)
                ))
                .sorted(
                    Comparator.comparingDouble(Prediction::probability)
                        .reversed()
                        .thenComparing(Prediction::token)
                )
                .limit(limit)
                .toList();
        }

        @Override
        public double perplexity(List<List<String>> documents) {
            double loss = 0.0;
            long count = 0;

            for (List<String> document : documents) {
                List<String> sequence = new ArrayList<>();
                sequence.add("<BOS>");
                sequence.addAll(document);
                sequence.add("<EOS>");

                for (int i = 0; i < sequence.size() - 1; i++) {
                    loss -= Math.log(
                        probability(sequence.get(i), sequence.get(i + 1))
                    );
                    count++;
                }
            }

            if (count == 0) {
                throw new NLPException("Cannot evaluate empty corpus.");
            }

            return Math.exp(loss / count);
        }
    }

    static class NLPService {
        private final Tokenizer tokenizer = new Tokenizer();
        private final Vocabulary vocabulary = new Vocabulary(500, 1);
        private final EmbeddingService embeddings =
            new EmbeddingService(32, "enterprise-nlp");

        private LanguageModel languageModel;
        private boolean trained;

        void train(List<String> documents) {
            if (documents == null || documents.isEmpty()) {
                throw new NLPException("Training corpus is required.");
            }

            List<List<String>> tokenized = documents.stream()
                .map(tokenizer::tokenValues)
                .toList();

            if (tokenized.stream().allMatch(List::isEmpty)) {
                throw new NLPException("Corpus has no valid tokens.");
            }

            vocabulary.build(tokenized);

            languageModel = new BigramLanguageModel(
                vocabulary, 0.1
            );

            languageModel.train(tokenized);
            trained = true;
        }

        void analyze(String text) {
            if (!trained) {
                throw new NLPException("Model has not been trained.");
            }

            List<String> tokens = tokenizer.tokenValues(text);

            System.out.println("TOKENS: " + tokens);
            System.out.println(
                "TOKEN IDS: " + vocabulary.encodeAll(tokens)
            );

            if (!tokens.isEmpty()) {
                System.out.println(
                    "EMBEDDING DIMENSION: " +
                    embeddings.encode(tokens.get(0)).length
                );

                System.out.println("NEXT TOKEN PREDICTIONS:");

                languageModel.predict(
                    tokens.get(tokens.size() - 1), 5
                ).forEach(System.out::println);
            }

            System.out.println(
                "SENTENCE PROBABILITY: " +
                sentenceProbability(tokens)
            );
        }

        double sentenceProbability(List<String> tokens) {
            List<String> sequence = new ArrayList<>();
            sequence.add("<BOS>");
            sequence.addAll(tokens);
            sequence.add("<EOS>");

            double logProbability = 0.0;

            for (int i = 0; i < sequence.size() - 1; i++) {
                logProbability += Math.log(
                    languageModel.probability(
                        sequence.get(i), sequence.get(i + 1)
                    )
                );
            }

            return Math.exp(logProbability);
        }

        ModelMetrics evaluate(List<String> documents) {
            List<List<String>> tokenized = documents.stream()
                .map(tokenizer::tokenValues)
                .toList();

            return new ModelMetrics(
                vocabulary.size(),
                documents.size(),
                languageModel.perplexity(tokenized)
            );
        }
    }

    public static void main(String[] args) {
        try {
            List<String> corpus = List.of(
                "Natural language processing studies language.",
                "Language models predict the next word.",
                "Tokenization converts text into tokens.",
                "Vocabulary assigns numerical identifiers.",
                "Embeddings represent tokens as vectors.",
                "Statistical language models learn probabilities."
            );

            NLPService service = new NLPService();

            service.train(corpus);

            service.analyze(
                "Language models predict natural language."
            );

            System.out.println(
                "MODEL METRICS: " + service.evaluate(corpus)
            );

        } catch (NLPException exception) {
            System.err.println("NLP failure: " + exception.getMessage());
            System.exit(1);
        }
    }
}
