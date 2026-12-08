BEGIN;

CREATE SCHEMA IF NOT EXISTS nlp;

SET search_path TO nlp, public;

CREATE TABLE IF NOT EXISTS corpora (
    corpus_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    corpus_name VARCHAR(150) NOT NULL UNIQUE,
    description TEXT NOT NULL DEFAULT '',
    language_code VARCHAR(10) NOT NULL DEFAULT 'en',
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT valid_language_code
        CHECK (language_code ~ '^[a-z]{2}(-[A-Z]{2})?$')
);

CREATE TABLE IF NOT EXISTS documents (
    document_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    corpus_id BIGINT NOT NULL REFERENCES corpora(corpus_id)
        ON DELETE CASCADE,
    document_text TEXT NOT NULL,
    document_hash TEXT NOT NULL,
    split_type VARCHAR(15) NOT NULL DEFAULT 'train',
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(corpus_id, document_hash),
    CHECK (split_type IN ('train', 'validation', 'test')),
    CHECK (length(document_text) <= 1000000)
);

CREATE TABLE IF NOT EXISTS tokens (
    token_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    token_text VARCHAR(200) NOT NULL UNIQUE,
    token_type VARCHAR(20) NOT NULL DEFAULT 'word',
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CHECK (token_type IN (
        'special', 'word', 'number', 'punctuation', 'subword'
    ))
);

CREATE TABLE IF NOT EXISTS document_tokens (
    document_id BIGINT NOT NULL REFERENCES documents(document_id)
        ON DELETE CASCADE,
    position INTEGER NOT NULL CHECK (position >= 0),
    token_id BIGINT NOT NULL REFERENCES tokens(token_id),
    PRIMARY KEY(document_id, position)
);

CREATE INDEX IF NOT EXISTS idx_document_tokens_token
    ON document_tokens(token_id);

CREATE INDEX IF NOT EXISTS idx_documents_corpus_split
    ON documents(corpus_id, split_type);

CREATE TABLE IF NOT EXISTS vocabularies (
    vocabulary_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    corpus_id BIGINT NOT NULL REFERENCES corpora(corpus_id)
        ON DELETE CASCADE,
    vocabulary_name VARCHAR(150) NOT NULL,
    vocabulary_size INTEGER NOT NULL DEFAULT 4,
    minimum_frequency INTEGER NOT NULL DEFAULT 1,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(corpus_id, vocabulary_name),
    CHECK (vocabulary_size >= 4),
    CHECK (minimum_frequency >= 1)
);

CREATE TABLE IF NOT EXISTS vocabulary_entries (
    vocabulary_id BIGINT NOT NULL REFERENCES vocabularies(vocabulary_id)
        ON DELETE CASCADE,
    token_id BIGINT NOT NULL REFERENCES tokens(token_id),
    token_index INTEGER NOT NULL CHECK (token_index >= 0),
    frequency BIGINT NOT NULL DEFAULT 0 CHECK (frequency >= 0),
    PRIMARY KEY(vocabulary_id, token_id),
    UNIQUE(vocabulary_id, token_index)
);

CREATE INDEX IF NOT EXISTS idx_vocabulary_frequency
    ON vocabulary_entries(vocabulary_id, frequency DESC);

CREATE TABLE IF NOT EXISTS embedding_models (
    embedding_model_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    vocabulary_id BIGINT NOT NULL REFERENCES vocabularies(vocabulary_id),
    model_name VARCHAR(150) NOT NULL,
    dimensions INTEGER NOT NULL,
    algorithm VARCHAR(30) NOT NULL,
    status VARCHAR(20) NOT NULL DEFAULT 'created',
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(vocabulary_id, model_name),
    CHECK (dimensions BETWEEN 1 AND 10000),
    CHECK (algorithm IN (
        'word2vec', 'glove', 'fasttext',
        'hash_projection', 'custom'
    )),
    CHECK (status IN ('created', 'training', 'trained', 'failed'))
);

CREATE TABLE IF NOT EXISTS embeddings (
    embedding_model_id BIGINT NOT NULL
        REFERENCES embedding_models(embedding_model_id)
        ON DELETE CASCADE,
    token_id BIGINT NOT NULL REFERENCES tokens(token_id),
    vector_data DOUBLE PRECISION[] NOT NULL,
    PRIMARY KEY(embedding_model_id, token_id),
    CHECK (cardinality(vector_data) > 0),
    CHECK (array_position(vector_data, NULL) IS NULL)
);

CREATE TABLE IF NOT EXISTS language_models (
    language_model_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    vocabulary_id BIGINT NOT NULL REFERENCES vocabularies(vocabulary_id),
    model_name VARCHAR(150) NOT NULL,
    ngram_order INTEGER NOT NULL DEFAULT 2,
    smoothing_alpha DOUBLE PRECISION NOT NULL DEFAULT 0.1,
    status VARCHAR(20) NOT NULL DEFAULT 'created',
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(vocabulary_id, model_name),
    CHECK (ngram_order BETWEEN 1 AND 10),
    CHECK (smoothing_alpha > 0),
    CHECK (status IN ('created', 'training', 'trained', 'failed'))
);

CREATE TABLE IF NOT EXISTS ngram_counts (
    language_model_id BIGINT NOT NULL
        REFERENCES language_models(language_model_id)
        ON DELETE CASCADE,
    context_token_id BIGINT NOT NULL REFERENCES tokens(token_id),
    target_token_id BIGINT NOT NULL REFERENCES tokens(token_id),
    occurrence_count BIGINT NOT NULL CHECK (occurrence_count >= 0),
    PRIMARY KEY(
        language_model_id,
        context_token_id,
        target_token_id
    )
);

CREATE INDEX IF NOT EXISTS idx_ngram_context
    ON ngram_counts(language_model_id, context_token_id);

CREATE TABLE IF NOT EXISTS model_evaluations (
    evaluation_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    language_model_id BIGINT NOT NULL
        REFERENCES language_models(language_model_id),
    evaluation_split VARCHAR(15) NOT NULL,
    perplexity DOUBLE PRECISION,
    token_count BIGINT NOT NULL,
    evaluated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CHECK (evaluation_split IN ('validation', 'test')),
    CHECK (token_count >= 0),
    CHECK (perplexity IS NULL OR perplexity > 0)
);

-- Install special tokens with stable identifiers.
INSERT INTO tokens(token_text, token_type)
VALUES
    ('<PAD>', 'special'),
    ('<UNK>', 'special'),
    ('<BOS>', 'special'),
    ('<EOS>', 'special')
ON CONFLICT (token_text) DO NOTHING;

INSERT INTO corpora(corpus_name, description)
VALUES (
    'nlp_fundamentals',
    'Educational corpus for tokenization, vocabulary, embeddings and language modeling.'
)
ON CONFLICT (corpus_name) DO NOTHING;

INSERT INTO documents(
    corpus_id, document_text, document_hash, split_type
)
SELECT
    c.corpus_id,
    sample.document_text,
    md5(sample.document_text),
    sample.split_type
FROM corpora c
CROSS JOIN (
    VALUES
        ('Natural language processing studies language.', 'train'),
        ('Language models predict the next word.', 'train'),
        ('Tokenization converts text into tokens.', 'train'),
        ('Vocabulary assigns numerical identifiers.', 'train'),
        ('Embeddings represent tokens as vectors.', 'train'),
        ('Statistical language models learn probabilities.', 'validation'),
        ('Natural language systems process human text.', 'test')
) AS sample(document_text, split_type)
WHERE c.corpus_name = 'nlp_fundamentals'
ON CONFLICT (corpus_id, document_hash) DO NOTHING;

-- Database-level tokenization for the demonstration corpus.
CREATE OR REPLACE FUNCTION tokenize_document(
    p_document_id BIGINT
)
RETURNS INTEGER
LANGUAGE plpgsql
AS $$
DECLARE
    v_text TEXT;
    v_token TEXT;
    v_position INTEGER := 0;
    v_count INTEGER := 0;
BEGIN
    SELECT document_text
    INTO v_text
    FROM documents
    WHERE document_id = p_document_id
    FOR UPDATE;

    IF NOT FOUND THEN
        RAISE EXCEPTION 'Document % does not exist', p_document_id;
    END IF;

    DELETE FROM document_tokens
    WHERE document_id = p_document_id;

    FOR v_token IN
        SELECT match[1]
        FROM regexp_matches(
            lower(v_text),
            '([[:alpha:]]+(''[[:alpha:]]+)?|[0-9]+(\.[0-9]+)?|[^[:alnum:][:space:]])',
            'g'
        ) AS match
    LOOP
        INSERT INTO tokens(token_text, token_type)
        VALUES (
            v_token,
            CASE
                WHEN v_token ~ '^[0-9]' THEN 'number'
                WHEN v_token ~ '^[[:alpha:]]' THEN 'word'
                ELSE 'punctuation'
            END
        )
        ON CONFLICT (token_text) DO NOTHING;

        INSERT INTO document_tokens(
            document_id, position, token_id
        )
        SELECT p_document_id, v_position, token_id
        FROM tokens
        WHERE token_text = v_token;

        v_position := v_position + 1;
        v_count := v_count + 1;
    END LOOP;

    RETURN v_count;
END;
$$;

-- Build vocabulary entries from document frequencies.
CREATE OR REPLACE FUNCTION build_vocabulary(
    p_vocabulary_id BIGINT
)
RETURNS INTEGER
LANGUAGE plpgsql
AS $$
DECLARE
    v_corpus_id BIGINT;
    v_min_frequency INTEGER;
    v_count INTEGER;
BEGIN
    SELECT corpus_id, minimum_frequency
    INTO v_corpus_id, v_min_frequency
    FROM vocabularies
    WHERE vocabulary_id = p_vocabulary_id
    FOR UPDATE;

    IF NOT FOUND THEN
        RAISE EXCEPTION 'Vocabulary does not exist';
    END IF;

    DELETE FROM vocabulary_entries
    WHERE vocabulary_id = p_vocabulary_id;

    WITH frequencies AS (
        SELECT
            dt.token_id,
            COUNT(*) AS frequency
        FROM document_tokens dt
        JOIN documents d USING (document_id)
        WHERE d.corpus_id = v_corpus_id
          AND d.split_type = 'train'
        GROUP BY dt.token_id
    ),
    special_tokens AS (
        SELECT token_id, 0::BIGINT AS frequency
        FROM tokens
        WHERE token_text IN ('<PAD>', '<UNK>', '<BOS>', '<EOS>')
    ),
    ranked AS (
        SELECT token_id, frequency
        FROM (
            SELECT * FROM special_tokens
            UNION ALL
            SELECT token_id, frequency
            FROM frequencies
            WHERE frequency >= v_min_frequency
              AND token_id NOT IN (
                  SELECT token_id FROM special_tokens
              )
        ) combined
    ),
    numbered AS (
        SELECT
            token_id,
            frequency,
            ROW_NUMBER() OVER (
                ORDER BY
                    CASE WHEN frequency = 0 THEN 0 ELSE 1 END,
                    frequency DESC,
                    token_id
            ) - 1 AS token_index
        FROM ranked
    )
    INSERT INTO vocabulary_entries(
        vocabulary_id, token_id, token_index, frequency
    )
    SELECT
        p_vocabulary_id,
        token_id,
        token_index,
        frequency
    FROM numbered;

    GET DIAGNOSTICS v_count = ROW_COUNT;

    UPDATE vocabularies
    SET vocabulary_size = v_count
    WHERE vocabulary_id = p_vocabulary_id;

    RETURN v_count;
END;
$$;

-- Record corpus tokenization.
DO $$
DECLARE
    record_row RECORD;
BEGIN
    FOR record_row IN
        SELECT document_id
        FROM documents
        ORDER BY document_id
    LOOP
        PERFORM tokenize_document(record_row.document_id);
    END LOOP;
END;
$$;

INSERT INTO vocabularies(
    corpus_id, vocabulary_name, minimum_frequency
)
SELECT corpus_id, 'baseline_vocabulary', 1
FROM corpora
WHERE corpus_name = 'nlp_fundamentals'
ON CONFLICT (corpus_id, vocabulary_name) DO NOTHING;

SELECT build_vocabulary(vocabulary_id)
FROM vocabularies
WHERE vocabulary_name = 'baseline_vocabulary';

INSERT INTO embedding_models(
    vocabulary_id, model_name, dimensions, algorithm, status
)
SELECT
    vocabulary_id,
    'demonstration_embeddings',
    32,
    'hash_projection',
    'created'
FROM vocabularies
WHERE vocabulary_name = 'baseline_vocabulary'
ON CONFLICT (vocabulary_id, model_name) DO NOTHING;

INSERT INTO language_models(
    vocabulary_id, model_name, ngram_order, smoothing_alpha, status
)
SELECT
    vocabulary_id,
    'baseline_bigram',
    2,
    0.1,
    'created'
FROM vocabularies
WHERE vocabulary_name = 'baseline_vocabulary'
ON CONFLICT (vocabulary_id, model_name) DO NOTHING;

-- Create bigram counts using adjacent tokens and sentence boundaries.
CREATE OR REPLACE FUNCTION build_bigram_counts(
    p_language_model_id BIGINT
)
RETURNS BIGINT
LANGUAGE plpgsql
AS $$
DECLARE
    v_vocabulary_id BIGINT;
    v_count BIGINT;
BEGIN
    SELECT vocabulary_id
    INTO v_vocabulary_id
    FROM language_models
    WHERE language_model_id = p_language_model_id
    FOR UPDATE;

    IF NOT FOUND THEN
        RAISE EXCEPTION 'Language model does not exist';
    END IF;

    DELETE FROM ngram_counts
    WHERE language_model_id = p_language_model_id;

    WITH sequences AS (
        SELECT
            d.document_id,
            COALESCE(
                array_agg(t.token_id ORDER BY dt.position)
                    FILTER (WHERE dt.token_id IS NOT NULL),
                ARRAY[]::BIGINT[]
            ) AS token_ids
        FROM documents d
        LEFT JOIN document_tokens dt USING (document_id)
        LEFT JOIN tokens t USING (token_id)
        WHERE d.corpus_id = (
            SELECT corpus_id
            FROM vocabularies
            WHERE vocabulary_id = v_vocabulary_id
        )
          AND d.split_type = 'train'
        GROUP BY d.document_id
    ),
    boundaries AS (
        SELECT
            document_id,
            array_prepend(
                (SELECT token_id FROM tokens WHERE token_text = '<BOS>'),
                array_append(
                    token_ids,
                    (SELECT token_id FROM tokens WHERE token_text = '<EOS>')
                )
            ) AS sequence
        FROM sequences
    ),
    pairs AS (
        SELECT
            sequence[i] AS context_id,
            sequence[i + 1] AS target_id
        FROM boundaries
        CROSS JOIN LATERAL generate_subscripts(
            sequence, 1
        ) AS indexes(i)
        WHERE i < cardinality(sequence)
    )
    INSERT INTO ngram_counts(
        language_model_id,
        context_token_id,
        target_token_id,
        occurrence_count
    )
    SELECT
        p_language_model_id,
        context_id,
        target_id,
        COUNT(*)
    FROM pairs
    GROUP BY context_id, target_id;

    GET DIAGNOSTICS v_count = ROW_COUNT;

    UPDATE language_models
    SET status = 'trained'
    WHERE language_model_id = p_language_model_id;

    RETURN v_count;
END;
$$;

SELECT build_bigram_counts(language_model_id)
FROM language_models
WHERE model_name = 'baseline_bigram';

-- Retrieval: tokens and their positions.
SELECT
    d.document_id,
    d.document_text,
    dt.position,
    t.token_text
FROM documents d
JOIN document_tokens dt USING (document_id)
JOIN tokens t USING (token_id)
ORDER BY d.document_id, dt.position;

-- Vocabulary report.
SELECT
    v.vocabulary_name,
    t.token_text,
    ve.token_index,
    ve.frequency
FROM vocabulary_entries ve
JOIN vocabularies v USING (vocabulary_id)
JOIN tokens t USING (token_id)
ORDER BY ve.token_index;

-- Frequency aggregation.
SELECT
    t.token_text,
    COUNT(*) AS corpus_frequency
FROM document_tokens dt
JOIN tokens t USING (token_id)
GROUP BY t.token_text
ORDER BY corpus_frequency DESC, t.token_text
LIMIT 20;

-- Smoothed bigram probability retrieval.
CREATE OR REPLACE FUNCTION bigram_probability(
    p_language_model_id BIGINT,
    p_context_token_id BIGINT,
    p_target_token_id BIGINT
)
RETURNS DOUBLE PRECISION
LANGUAGE sql
STABLE
AS $$
    SELECT
        (
            COALESCE(n.occurrence_count, 0) + lm.smoothing_alpha
        )
        /
        (
            COALESCE(context.total_count, 0)
            + lm.smoothing_alpha * v.vocabulary_size
        )
    FROM language_models lm
    JOIN vocabularies v USING (vocabulary_id)
    LEFT JOIN ngram_counts n
        ON n.language_model_id = lm.language_model_id
       AND n.context_token_id = p_context_token_id
       AND n.target_token_id = p_target_token_id
    LEFT JOIN LATERAL (
        SELECT COALESCE(SUM(occurrence_count), 0) AS total_count
        FROM ngram_counts
        WHERE language_model_id = p_language_model_id
          AND context_token_id = p_context_token_id
    ) context ON TRUE
    WHERE lm.language_model_id = p_language_model_id;
$$;

-- Prediction report.
SELECT
    context.token_text AS context,
    target.token_text AS predicted_token,
    bigram_probability(
        lm.language_model_id,
        n.context_token_id,
        n.target_token_id
    ) AS probability
FROM ngram_counts n
JOIN language_models lm USING (language_model_id)
JOIN tokens context
    ON context.token_id = n.context_token_id
JOIN tokens target
    ON target.token_id = n.target_token_id
WHERE lm.model_name = 'baseline_bigram'
ORDER BY probability DESC
LIMIT 20;

-- Embedding storage integrity validation.
CREATE OR REPLACE FUNCTION validate_embedding_dimensions()
RETURNS TRIGGER
LANGUAGE plpgsql
AS $$
DECLARE
    expected_dimensions INTEGER;
BEGIN
    SELECT dimensions
    INTO expected_dimensions
    FROM embedding_models
    WHERE embedding_model_id = NEW.embedding_model_id;

    IF NOT FOUND THEN
        RAISE EXCEPTION 'Embedding model does not exist';
    END IF;

    IF cardinality(NEW.vector_data) <> expected_dimensions THEN
        RAISE EXCEPTION
            'Expected % dimensions, received %',
            expected_dimensions,
            cardinality(NEW.vector_data);
    END IF;

    IF EXISTS (
        SELECT 1
        FROM unnest(NEW.vector_data) AS value
        WHERE NOT isfinite(value)
    ) THEN
        RAISE EXCEPTION 'Embedding contains non-finite values';
    END IF;

    RETURN NEW;
END;
$$;

DROP TRIGGER IF EXISTS trg_validate_embedding
ON embeddings;

CREATE TRIGGER trg_validate_embedding
BEFORE INSERT OR UPDATE ON embeddings
FOR EACH ROW
EXECUTE FUNCTION validate_embedding_dimensions();

-- Corpus reporting view.
CREATE OR REPLACE VIEW corpus_statistics AS
SELECT
    c.corpus_id,
    c.corpus_name,
    COUNT(DISTINCT d.document_id) AS document_count,
    COUNT(dt.position) AS token_count,
    COUNT(DISTINCT dt.token_id) AS unique_token_count,
    COUNT(DISTINCT d.document_id)
        FILTER (WHERE d.split_type = 'train') AS training_documents,
    COUNT(DISTINCT d.document_id)
        FILTER (WHERE d.split_type = 'validation') AS validation_documents,
    COUNT(DISTINCT d.document_id)
        FILTER (WHERE d.split_type = 'test') AS testing_documents
FROM corpora c
LEFT JOIN documents d USING (corpus_id)
LEFT JOIN document_tokens dt USING (document_id)
GROUP BY c.corpus_id, c.corpus_name;

SELECT * FROM corpus_statistics;

-- Invalid cases are rejected by database constraints:
-- dimensions = 0
-- negative token positions
-- negative frequencies
-- invalid document splits
-- duplicate vocabulary token indices
-- embedding vectors with incorrect dimensions

COMMIT;
