import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.HashSet;
import java.util.List;
import java.util.Set;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/*
 * Retrieval-Augmented Generation
 *
 * Java 17 standalone implementation.
 *
 * Features:
 * - Document validation
 * - Overlapping chunking
 * - SHA-256 feature-hashing embeddings
 * - Vector normalization
 * - Cosine similarity
 * - Top-K retrieval
 * - Grounded extractive answer generation
 */

public class RAGSystem {

    private static final int DIMENSIONS = 128;
    private static final int CHUNK_SIZE = 80;
    private static final int OVERLAP = 15;
    private static final int TOP_K = 3;
    private static final int MAX_DOCUMENTS = 1000;
    private static final int MAX_INPUT_LENGTH = 1_000_000;

    private static final Pattern TOKEN_PATTERN =
        Pattern.compile("[a-zA-Z0-9_]+");

    record Document(String id, String content) {}

    record Chunk(
        String documentId,
        int chunkId,
        String text,
        double[] embedding
    ) {}

    record RetrievalResult(
        Chunk chunk,
        double score
    ) {}

    private static String validateText(
        String value,
        String field
    ) {

        if (value == null) {
            throw new IllegalArgumentException(
                field + " cannot be null."
            );
        }

        String normalized = value.strip();

        if (normalized.isEmpty()) {
            throw new IllegalArgumentException(
                field + " cannot be empty."
            );
        }

        if (
            normalized.length() > MAX_INPUT_LENGTH ||
            normalized.indexOf('\0') >= 0
        ) {
            throw new IllegalArgumentException(
                field + " contains invalid or oversized input."
            );
        }

        return normalized;
    }

    private static List<String> tokenize(String text) {
        List<String> tokens = new ArrayList<>();

        Matcher matcher = TOKEN_PATTERN.matcher(
            text.toLowerCase()
        );

        while (matcher.find()) {
            tokens.add(matcher.group());
        }

        return tokens;
    }

    private static double[] embed(String text) {

        double[] vector = new double[DIMENSIONS];

        try {
            MessageDigest digest = MessageDigest.getInstance(
                "SHA-256"
            );

            for (String token : tokenize(text)) {
                byte[] hash = digest.digest(
                    token.getBytes(StandardCharsets.UTF_8)
                );

                long hashValue = 0;

                for (int i = 0; i < 8; i++) {
                    hashValue =
                        (hashValue << 8) |
                        (hash[i] & 0xffL);
                }

                int index = (int) Long.remainderUnsigned(
                    hashValue,
                    DIMENSIONS
                );

                double sign = (hash[8] & 1) == 0
                    ? 1.0
                    : -1.0;

                vector[index] += sign;
            }

            return normalize(vector);

        } catch (NoSuchAlgorithmException error) {
            throw new IllegalStateException(
                "SHA-256 is unavailable.",
                error
            );
        }
    }

    private static double[] normalize(double[] vector) {

        double magnitude = 0.0;

        for (double value : vector) {
            magnitude += value * value;
        }

        magnitude = Math.sqrt(magnitude);

        if (magnitude == 0.0) {
            return vector;
        }

        double[] normalized = new double[vector.length];

        for (int i = 0; i < vector.length; i++) {
            normalized[i] = vector[i] / magnitude;
        }

        return normalized;
    }

    private static double cosineSimilarity(
        double[] first,
        double[] second
    ) {

        if (
            first == null ||
            second == null ||
            first.length != second.length
        ) {
            throw new IllegalArgumentException(
                "Embedding dimensions do not match."
            );
        }

        double similarity = 0.0;

        for (int i = 0; i < first.length; i++) {
            similarity += first[i] * second[i];
        }

        return similarity;
    }

    private static List<Chunk> chunkDocument(
        Document document
    ) {

        String[] words = document.content().split("\\s+");

        List<Chunk> chunks = new ArrayList<>();

        int step = CHUNK_SIZE - OVERLAP;

        if (step <= 0) {
            throw new IllegalStateException(
                "Invalid chunk configuration."
            );
        }

        for (
            int start = 0;
            start < words.length;
            start += step
        ) {

            int end = Math.min(
                start + CHUNK_SIZE,
                words.length
            );

            String text = String.join(
                " ",
                Arrays.copyOfRange(words, start, end)
            );

            if (!text.isBlank()) {
                chunks.add(
                    new Chunk(
                        document.id(),
                        chunks.size(),
                        text,
                        embed(text)
                    )
                );
            }
        }

        return chunks;
    }

    static class VectorStore {

        private final List<Chunk> chunks = new ArrayList<>();

        private final Set<String> documentIds = new HashSet<>();

        public void addDocument(Document input) {

            if (input == null) {
                throw new IllegalArgumentException(
                    "Document cannot be null."
                );
            }

            String id = validateText(
                input.id(),
                "Document ID"
            );

            String content = validateText(
                input.content(),
                "Document content"
            );

            if (documentIds.size() >= MAX_DOCUMENTS) {
                throw new IllegalStateException(
                    "Maximum document count exceeded."
                );
            }

            if (documentIds.contains(id)) {
                throw new IllegalArgumentException(
                    "Duplicate document ID: " + id
                );
            }

            Document document = new Document(id, content);

            List<Chunk> newChunks = chunkDocument(document);

            if (chunks.size() + newChunks.size() > 100_000) {
                throw new IllegalStateException(
                    "Vector store capacity exceeded."
                );
            }

            chunks.addAll(newChunks);
            documentIds.add(id);
        }

        public List<RetrievalResult> search(
            String query,
            int topK
        ) {

            query = validateText(query, "Query");

            if (topK < 1 || topK > 100) {
                throw new IllegalArgumentException(
                    "topK must be between 1 and 100."
                );
            }

            double[] queryEmbedding = embed(query);

            List<RetrievalResult> results =
                new ArrayList<>();

            for (Chunk chunk : chunks) {

                double score = cosineSimilarity(
                    queryEmbedding,
                    chunk.embedding()
                );

                results.add(
                    new RetrievalResult(chunk, score)
                );
            }

            results.sort(
                Comparator
                    .comparingDouble(RetrievalResult::score)
                    .reversed()
                    .thenComparing(
                        result -> result.chunk().documentId()
                    )
                    .thenComparingInt(
                        result -> result.chunk().chunkId()
                    )
            );

            return new ArrayList<>(
                results.subList(
                    0,
                    Math.min(topK, results.size())
                )
            );
        }
    }

    private static String generateAnswer(
        String query,
        List<RetrievalResult> results
    ) {

        Set<String> queryTerms = new HashSet<>(
            tokenize(query)
        );

        if (results.isEmpty()) {
            return "No relevant information was found.";
        }

        StringBuilder answer = new StringBuilder();

        for (RetrievalResult result : results) {

            if (result.score() <= 0.0) {
                continue;
            }

            String[] sentences = result.chunk()
                .text()
                .split("(?<=[.!?])\\s+");

            String bestSentence = "";
            int bestOverlap = 0;

            for (String sentence : sentences) {

                Set<String> sentenceTerms = new HashSet<>(
                    tokenize(sentence)
                );

                sentenceTerms.retainAll(queryTerms);

                int overlap = sentenceTerms.size();

                if (overlap > bestOverlap) {
                    bestOverlap = overlap;
                    bestSentence = sentence.strip();
                }
            }

            if (bestOverlap > 0) {

                answer.append(bestSentence)
                    .append(" [Source: ")
                    .append(result.chunk().documentId())
                    .append(", chunk: ")
                    .append(result.chunk().chunkId())
                    .append(", similarity: ")
                    .append(String.format(
                        "%.4f",
                        result.score()
                    ))
                    .append("]")
                    .append(System.lineSeparator());
            }
        }

        if (answer.isEmpty()) {
            return "Insufficient relevant evidence was retrieved.";
        }

        return answer.toString();
    }

    public static void main(String[] args) {

        try {

            String query = args.length > 0
                ? String.join(" ", args)
                : "How does vector search retrieve relevant documents?";

            query = validateText(query, "Query");

            List<Document> documents = List.of(
                new Document(
                    "DOC001",
                    "Retrieval-Augmented Generation combines "
                    + "information retrieval with language generation. "
                    + "It retrieves external knowledge before generating "
                    + "a response. RAG improves factual grounding."
                ),
                new Document(
                    "DOC002",
                    "Embeddings represent text as numerical vectors. "
                    + "Cosine similarity measures semantic similarity. "
                    + "Vector databases store embeddings and support "
                    + "nearest-neighbor retrieval."
                ),
                new Document(
                    "DOC003",
                    "Chunking divides large documents into smaller "
                    + "sections. Overlapping chunks preserve context. "
                    + "Chunk size affects retrieval precision and recall."
                ),
                new Document(
                    "DOC004",
                    "A RAG pipeline embeds a user query and retrieves "
                    + "relevant document chunks. Retrieved passages "
                    + "become context for a language model. The model "
                    + "generates an evidence-grounded response."
                )
            );

            VectorStore store = new VectorStore();

            for (Document document : documents) {
                store.addDocument(document);
            }

            List<RetrievalResult> results = store.search(
                query,
                TOP_K
            );

            System.out.println("\nRETRIEVED CHUNKS");
            System.out.println("=".repeat(60));

            for (RetrievalResult result : results) {

                System.out.println(
                    "\nDocument: " +
                    result.chunk().documentId()
                );

                System.out.println(
                    "Chunk: " +
                    result.chunk().chunkId()
                );

                System.out.printf(
                    "Similarity: %.4f%n",
                    result.score()
                );

                System.out.println(
                    "Text: " +
                    result.chunk().text()
                );
            }

            System.out.println("\nGENERATED ANSWER");
            System.out.println("=".repeat(60));

            System.out.println(
                generateAnswer(query, results)
            );

        } catch (IllegalArgumentException | IllegalStateException error) {

            System.err.println(
                "Error: " + error.getMessage()
            );

            System.exit(1);
        }
    }
}
