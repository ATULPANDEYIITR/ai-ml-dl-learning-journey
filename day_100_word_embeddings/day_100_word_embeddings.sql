-- ============================================================
-- WORD EMBEDDINGS DATABASE
-- PostgreSQL 15+
--
-- Models:
-- 1. Corpus and document processing
-- 2. Vocabulary and token frequencies
-- 3. CBOW and Skip-Gram training examples
-- 4. GloVe co-occurrence statistics
-- 5. Static and contextual embedding storage
-- 6. Training runs, evaluation and model governance
-- ============================================================

BEGIN;

CREATE SCHEMA IF NOT EXISTS embeddings;

SET search_path TO embeddings, public;

-- ------------------------------------------------------------
-- ENUMERATED DOMAIN TYPES
-- ------------------------------------------------------------

CREATE TYPE model_architecture AS ENUM (
    'CBOW',
    'SKIP_GRAM',
    'GLOVE',
    'CONTEXTUAL'
);

CREATE TYPE training_status AS ENUM (
    'CREATED',
    'VALIDATED',
    'TRAINING',
    'COMPLETED',
    'FAILED'
);

CREATE TYPE representation_type AS ENUM (
    'STATIC',
    'CONTEXTUAL'
);

-- ------------------------------------------------------------
-- CORPUS MANAGEMENT
-- ------------------------------------------------------------

CREATE TABLE corpora (
    corpus_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    corpus_name VARCHAR(150) NOT NULL UNIQUE,
    description TEXT NOT NULL DEFAULT '',
    language_code VARCHAR(10) NOT NULL DEFAULT 'en',
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CHECK (length(trim(corpus_name)) > 0)
);

CREATE TABLE documents (
    document_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    corpus_id BIGINT NOT NULL REFERENCES corpora(corpus_id)
        ON DELETE CASCADE,
    document_text TEXT NOT NULL,
    document_hash VARCHAR(64) NOT NULL,
    token_count INTEGER NOT NULL DEFAULT 0,
    is_valid BOOLEAN NOT NULL DEFAULT TRUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (corpus_id, document_hash),
    CHECK (length(trim(document_text)) > 0),
    CHECK (token_count >= 0)
);

CREATE INDEX idx_documents_corpus
    ON documents(corpus_id);

-- ------------------------------------------------------------
-- VOCABULARY
-- ------------------------------------------------------------

CREATE TABLE vocabulary (
    vocabulary_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    corpus_id BIGINT NOT NULL REFERENCES corpora(corpus_id)
        ON DELETE CASCADE,
    token VARCHAR(100) NOT NULL,
    frequency BIGINT NOT NULL DEFAULT 0,
    token_index INTEGER NOT NULL,
    document_frequency BIGINT NOT NULL DEFAULT 0,
    UNIQUE (corpus_id, token),
    UNIQUE (corpus_id, token_index),
    CHECK (frequency > 0),
    CHECK (document_frequency >= 0),
    CHECK (token_index >= 0),
    CHECK (length(trim(token)) > 0)
);

CREATE INDEX idx_vocabulary_frequency
    ON vocabulary(corpus_id, frequency DESC);

-- ------------------------------------------------------------
-- MODEL REGISTRY
-- ------------------------------------------------------------

CREATE TABLE embedding_models (
    model_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    corpus_id BIGINT NOT NULL REFERENCES corpora(corpus_id),
    model_name VARCHAR(150) NOT NULL,
    architecture model_architecture NOT NULL,
    dimension INTEGER NOT NULL,
    window_size INTEGER NOT NULL,
    minimum_frequency INTEGER NOT NULL DEFAULT 1,
    learning_rate NUMERIC(12, 8) NOT NULL,
    epochs INTEGER NOT NULL,
    seed BIGINT NOT NULL DEFAULT 42,
    status training_status NOT NULL DEFAULT 'CREATED',
    training_started_at TIMESTAMPTZ,
    training_completed_at TIMESTAMPTZ,
    UNIQUE (corpus_id, model_name),
    CHECK (dimension >= 2),
    CHECK (window_size >= 1),
    CHECK (minimum_frequency >= 1),
    CHECK (learning_rate > 0),
    CHECK (epochs > 0),
    CHECK (
        training_completed_at IS NULL
        OR training_started_at IS NOT NULL
    ),
    CHECK (
        training_completed_at IS NULL
        OR training_completed_at >= training_started_at
    )
);

CREATE INDEX idx_models_status
    ON embedding_models(status, architecture);

-- ------------------------------------------------------------
-- TOKEN OCCURRENCES
-- ------------------------------------------------------------

CREATE TABLE token_occurrences (
    occurrence_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    document_id BIGINT NOT NULL REFERENCES documents(document_id)
        ON DELETE CASCADE,
    vocabulary_id BIGINT NOT NULL REFERENCES vocabulary(vocabulary_id),
    token_position INTEGER NOT NULL,
    sentence_number INTEGER NOT NULL DEFAULT 1,
    CHECK (token_position >= 0),
    CHECK (sentence_number >= 1),
    UNIQUE (document_id, sentence_number, token_position)
);

CREATE INDEX idx_occurrences_document_position
    ON token_occurrences(
        document_id,
        sentence_number,
        token_position
    );

CREATE INDEX idx_occurrences_vocabulary
    ON token_occurrences(vocabulary_id);

-- ------------------------------------------------------------
-- CBOW AND SKIP-GRAM TRAINING EXAMPLES
-- ------------------------------------------------------------

CREATE TABLE training_examples (
    example_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    model_id BIGINT NOT NULL REFERENCES embedding_models(model_id)
        ON DELETE CASCADE,
    architecture model_architecture NOT NULL,
    target_vocabulary_id BIGINT NOT NULL
        REFERENCES vocabulary(vocabulary_id),
    context_vocabulary_ids BIGINT[] NOT NULL,
    source_document_id BIGINT REFERENCES documents(document_id),
    source_position INTEGER NOT NULL,
    CHECK (architecture IN ('CBOW', 'SKIP_GRAM')),
    CHECK (cardinality(context_vocabulary_ids) > 0),
    CHECK (source_position >= 0)
);

CREATE INDEX idx_examples_model
    ON training_examples(model_id, architecture);

-- ------------------------------------------------------------
-- GLOVE GLOBAL CO-OCCURRENCE MATRIX
-- ------------------------------------------------------------

CREATE TABLE cooccurrence_counts (
    corpus_id BIGINT NOT NULL REFERENCES corpora(corpus_id)
        ON DELETE CASCADE,
    center_vocabulary_id BIGINT NOT NULL
        REFERENCES vocabulary(vocabulary_id),
    context_vocabulary_id BIGINT NOT NULL
        REFERENCES vocabulary(vocabulary_id),
    cooccurrence_count NUMERIC(20, 8) NOT NULL,
    PRIMARY KEY (
        corpus_id,
        center_vocabulary_id,
        context_vocabulary_id
    ),
    CHECK (center_vocabulary_id <> context_vocabulary_id),
    CHECK (cooccurrence_count > 0)
);

CREATE INDEX idx_cooccurrence_context
    ON cooccurrence_counts(
        corpus_id,
        context_vocabulary_id,
        cooccurrence_count DESC
    );

-- ------------------------------------------------------------
-- EMBEDDING STORAGE
-- PostgreSQL REAL[] stores each vector as a numeric array.
-- A separate vocabulary reference maintains token identity.
-- ------------------------------------------------------------

CREATE TABLE embedding_vectors (
    embedding_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    model_id BIGINT NOT NULL REFERENCES embedding_models(model_id)
        ON DELETE CASCADE,
    vocabulary_id BIGINT NOT NULL REFERENCES vocabulary(vocabulary_id),
    representation representation_type NOT NULL DEFAULT 'STATIC',
    vector_values REAL[] NOT NULL,
    context_key VARCHAR(255) NOT NULL DEFAULT '',
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CHECK (cardinality(vector_values) >= 2),
    UNIQUE (
        model_id,
        vocabulary_id,
        representation,
        context_key
    )
);

CREATE INDEX idx_embeddings_model
    ON embedding_vectors(model_id, representation);

-- ------------------------------------------------------------
-- TRAINING METRICS
-- ------------------------------------------------------------

CREATE TABLE training_metrics (
    metric_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    model_id BIGINT NOT NULL REFERENCES embedding_models(model_id)
        ON DELETE CASCADE,
    epoch_number INTEGER NOT NULL,
    training_loss DOUBLE PRECISION NOT NULL,
    validation_loss DOUBLE PRECISION,
    vocabulary_coverage NUMERIC(8, 6),
    recorded_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (model_id, epoch_number),
    CHECK (epoch_number >= 1),
    CHECK (training_loss >= 0),
    CHECK (
        validation_loss IS NULL OR validation_loss >= 0
    ),
    CHECK (
        vocabulary_coverage IS NULL
        OR vocabulary_coverage BETWEEN 0 AND 1
    )
);

-- ------------------------------------------------------------
-- MODEL EVALUATION
-- ------------------------------------------------------------

CREATE TABLE model_evaluations (
    evaluation_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    model_id BIGINT NOT NULL REFERENCES embedding_models(model_id)
        ON DELETE CASCADE,
    evaluation_name VARCHAR(100) NOT NULL,
    metric_name VARCHAR(80) NOT NULL,
    metric_value DOUBLE PRECISION NOT NULL,
    evaluation_dataset VARCHAR(150) NOT NULL,
    evaluated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CHECK (metric_value >= 0),
    UNIQUE (model_id, evaluation_name, metric_name)
);

-- ------------------------------------------------------------
-- DOMAIN INTEGRITY TRIGGERS
-- ------------------------------------------------------------

CREATE OR REPLACE FUNCTION validate_embedding_dimension()
RETURNS TRIGGER
LANGUAGE plpgsql
AS $$
DECLARE
    expected_dimension INTEGER;
    actual_dimension INTEGER;
BEGIN
    SELECT dimension
    INTO expected_dimension
    FROM embedding_models
    WHERE model_id = NEW.model_id;

    IF NOT FOUND THEN
        RAISE EXCEPTION 'Embedding model does not exist';
    END IF;

    actual_dimension := cardinality(NEW.vector_values);

    IF actual_dimension <> expected_dimension THEN
        RAISE EXCEPTION
            'Dimension mismatch: expected %, received %',
            expected_dimension,
            actual_dimension;
    END IF;

    IF EXISTS (
        SELECT 1
        FROM unnest(NEW.vector_values) AS element
        WHERE element IS NULL
           OR element::TEXT IN ('NaN', 'Infinity', '-Infinity')
    ) THEN
        RAISE EXCEPTION 'Embedding contains a non-finite value';
    END IF;

    RETURN NEW;
END;
$$;

CREATE TRIGGER trg_validate_embedding_dimension
BEFORE INSERT OR UPDATE ON embedding_vectors
FOR EACH ROW
EXECUTE FUNCTION validate_embedding_dimension();

CREATE OR REPLACE FUNCTION validate_training_transition()
RETURNS TRIGGER
LANGUAGE plpgsql
AS $$
BEGIN
    IF OLD.status = 'COMPLETED' AND NEW.status <> 'COMPLETED' THEN
        RAISE EXCEPTION 'Completed models cannot be reopened';
    END IF;

    IF OLD.status = 'FAILED' AND NEW.status <> 'FAILED' THEN
        RAISE EXCEPTION 'Failed models require a new training run';
    END IF;

    IF NEW.status = 'TRAINING'
       AND NEW.training_started_at IS NULL THEN
        NEW.training_started_at := CURRENT_TIMESTAMP;
    END IF;

    IF NEW.status = 'COMPLETED' THEN
        IF NEW.training_started_at IS NULL THEN
            RAISE EXCEPTION
                'Training start timestamp is required';
        END IF;

        NEW.training_completed_at := CURRENT_TIMESTAMP;
    END IF;

    IF NEW.status = 'FAILED' THEN
        NEW.training_completed_at := CURRENT_TIMESTAMP;
    END IF;

    RETURN NEW;
END;
$$;

CREATE TRIGGER trg_training_transition
BEFORE UPDATE ON embedding_models
FOR EACH ROW
EXECUTE FUNCTION validate_training_transition();

-- ------------------------------------------------------------
-- REUSABLE WINDOW-BASED CO-OCCURRENCE FUNCTION
-- Uses inverse-distance weighting.
-- ------------------------------------------------------------

CREATE OR REPLACE FUNCTION calculate_cooccurrence(
    p_corpus_id BIGINT,
    p_window INTEGER
)
RETURNS TABLE (
    center_id BIGINT,
    context_id BIGINT,
    weighted_count NUMERIC
)
LANGUAGE plpgsql
AS $$
BEGIN
    IF p_window < 1 OR p_window > 1000 THEN
        RAISE EXCEPTION 'Window must be between 1 and 1000';
    END IF;

    RETURN QUERY
    SELECT
        first_token.vocabulary_id,
        second_token.vocabulary_id,
        SUM(
            1.0 / ABS(
                first_token.token_position -
                second_token.token_position
            )
        )::NUMERIC
    FROM token_occurrences first_token
    JOIN token_occurrences second_token
      ON first_token.document_id = second_token.document_id
     AND first_token.sentence_number = second_token.sentence_number
     AND first_token.token_position <> second_token.token_position
     AND ABS(
         first_token.token_position -
         second_token.token_position
     ) <= p_window
    JOIN documents d
      ON d.document_id = first_token.document_id
    WHERE d.corpus_id = p_corpus_id
    GROUP BY
        first_token.vocabulary_id,
        second_token.vocabulary_id;
END;
$$;

-- ------------------------------------------------------------
-- GLOVE WEIGHTING FUNCTION
-- f(x) = min(1, (x / x_max)^alpha)
-- ------------------------------------------------------------

CREATE OR REPLACE FUNCTION glove_weight(
    p_count DOUBLE PRECISION,
    p_x_max DOUBLE PRECISION DEFAULT 100.0,
    p_alpha DOUBLE PRECISION DEFAULT 0.75
)
RETURNS DOUBLE PRECISION
LANGUAGE plpgsql
IMMUTABLE
STRICT
AS $$
BEGIN
    IF p_count <= 0 OR p_x_max <= 0
       OR p_alpha <= 0 OR p_alpha > 1 THEN
        RAISE EXCEPTION 'Invalid GloVe weighting parameters';
    END IF;

    RETURN LEAST(1.0, POWER(p_count / p_x_max, p_alpha));
END;
$$;

-- ------------------------------------------------------------
-- ANALYTICAL VIEWS
-- ------------------------------------------------------------

CREATE OR REPLACE VIEW vocabulary_statistics AS
SELECT
    c.corpus_name,
    v.token,
    v.frequency,
    v.document_frequency,
    v.token_index,
    ROUND(
        v.frequency::NUMERIC /
        NULLIF(SUM(v.frequency) OVER (
            PARTITION BY v.corpus_id
        ), 0),
        6
    ) AS relative_frequency
FROM vocabulary v
JOIN corpora c ON c.corpus_id = v.corpus_id;

CREATE OR REPLACE VIEW model_training_report AS
SELECT
    m.model_id,
    m.model_name,
    m.architecture,
    m.dimension,
    m.status,
    COUNT(DISTINCT tm.metric_id) AS recorded_epochs,
    AVG(tm.training_loss) AS average_training_loss,
    MIN(tm.training_loss) AS minimum_training_loss,
    MAX(tm.epoch_number) AS latest_epoch
FROM embedding_models m
LEFT JOIN training_metrics tm
    ON tm.model_id = m.model_id
GROUP BY
    m.model_id,
    m.model_name,
    m.architecture,
    m.dimension,
    m.status;

-- ------------------------------------------------------------
-- STORED PROCEDURE: STORE CO-OCCURRENCE RESULTS
-- ------------------------------------------------------------

CREATE OR REPLACE PROCEDURE refresh_cooccurrence(
    p_corpus_id BIGINT,
    p_window INTEGER
)
LANGUAGE plpgsql
AS $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM corpora
        WHERE corpus_id = p_corpus_id
    ) THEN
        RAISE EXCEPTION 'Corpus does not exist';
    END IF;

    DELETE FROM cooccurrence_counts
    WHERE corpus_id = p_corpus_id;

    INSERT INTO cooccurrence_counts (
        corpus_id,
        center_vocabulary_id,
        context_vocabulary_id,
        cooccurrence_count
    )
    SELECT
        p_corpus_id,
        center_id,
        context_id,
        weighted_count
    FROM calculate_cooccurrence(p_corpus_id, p_window)
    WHERE center_id <> context_id;

END;
$$;

-- ------------------------------------------------------------
-- SAMPLE DATA
-- ------------------------------------------------------------

INSERT INTO corpora (
    corpus_name,
    description,
    language_code
)
VALUES (
    'semantic_learning_corpus',
    'Small corpus for static and contextual word representation experiments.',
    'en'
);

INSERT INTO documents (
    corpus_id,
    document_text,
    document_hash,
    token_count
)
SELECT
    corpus_id,
    sample.document_text,
    sample.document_hash,
    sample.token_count
FROM corpora
CROSS JOIN (
    VALUES
    (
        'king queen kingdom royal power',
        repeat('a', 64),
        5
    ),
    (
        'king rules the kingdom',
        repeat('b', 64),
        4
    ),
    (
        'queen rules the kingdom',
        repeat('c', 64),
        4
    ),
    (
        'machine learning neural networks',
        repeat('d', 64),
        4
    ),
    (
        'neural networks learn representations',
        repeat('e', 64),
        4
    ),
    (
        'word embeddings capture semantic relationships',
        repeat('f', 64),
        5
    ),
    (
        'language models represent contextual meaning',
        repeat('g', 64),
        5
    )
) AS sample(document_text, document_hash, token_count)
WHERE corpora.corpus_name = 'semantic_learning_corpus';

-- Construct vocabulary using token frequencies.
INSERT INTO vocabulary (
    corpus_id,
    token,
    frequency,
    token_index,
    document_frequency
)
SELECT
    d.corpus_id,
    token_data.token,
    COUNT(*) AS frequency,
    ROW_NUMBER() OVER (
        PARTITION BY d.corpus_id
        ORDER BY token_data.token
    )::INTEGER - 1,
    COUNT(DISTINCT d.document_id)
FROM documents d
CROSS JOIN LATERAL regexp_matches(
    lower(d.document_text),
    '[a-z]+',
    'g'
) AS matches(token_array)
CROSS JOIN LATERAL (
    SELECT matches.token_array[1] AS token
) AS token_data
GROUP BY d.corpus_id, token_data.token;

-- Populate token occurrences with positional information.
-- Sample documents contain one sentence each.
INSERT INTO token_occurrences (
    document_id,
    vocabulary_id,
    token_position,
    sentence_number
)
SELECT
    d.document_id,
    v.vocabulary_id,
    occurrence.position - 1,
    1
FROM documents d
CROSS JOIN LATERAL regexp_matches(
    lower(d.document_text),
    '[a-z]+',
    'g'
) WITH ORDINALITY AS occurrence(token_array, position)
JOIN vocabulary v
  ON v.corpus_id = d.corpus_id
 AND v.token = occurrence.token_array[1];

-- Register independent model experiments.
INSERT INTO embedding_models (
    corpus_id,
    model_name,
    architecture,
    dimension,
    window_size,
    learning_rate,
    epochs
)
SELECT
    corpus_id,
    'word2vec_cbow_v1',
    'CBOW',
    50,
    2,
    0.025,
    100
FROM corpora
WHERE corpus_name = 'semantic_learning_corpus';

INSERT INTO embedding_models (
    corpus_id,
    model_name,
    architecture,
    dimension,
    window_size,
    learning_rate,
    epochs
)
SELECT
    corpus_id,
    'word2vec_skipgram_v1',
    'SKIP_GRAM',
    50,
    2,
    0.025,
    100
FROM corpora
WHERE corpus_name = 'semantic_learning_corpus';

INSERT INTO embedding_models (
    corpus_id,
    model_name,
    architecture,
    dimension,
    window_size,
    learning_rate,
    epochs
)
SELECT
    corpus_id,
    'glove_v1',
    'GLOVE',
    50,
    2,
    0.025,
    100
FROM corpora
WHERE corpus_name = 'semantic_learning_corpus';

INSERT INTO embedding_models (
    corpus_id,
    model_name,
    architecture,
    dimension,
    window_size,
    learning_rate,
    epochs
)
SELECT
    corpus_id,
    'contextual_attention_v1',
    'CONTEXTUAL',
    50,
    2,
    0.001,
    20
FROM corpora
WHERE corpus_name = 'semantic_learning_corpus';

-- ------------------------------------------------------------
-- WORKFLOW PROCESSING
-- ------------------------------------------------------------

UPDATE embedding_models
SET status = 'VALIDATED'
WHERE model_name = 'glove_v1';

UPDATE embedding_models
SET status = 'TRAINING'
WHERE model_name = 'glove_v1';

CALL refresh_cooccurrence(
    (
        SELECT corpus_id
        FROM corpora
        WHERE corpus_name = 'semantic_learning_corpus'
    ),
    2
);

-- Example epoch metrics.
INSERT INTO training_metrics (
    model_id,
    epoch_number,
    training_loss,
    validation_loss,
    vocabulary_coverage
)
SELECT
    model_id,
    1,
    0.842,
    0.913,
    0.95
FROM embedding_models
WHERE model_name = 'glove_v1';

INSERT INTO training_metrics (
    model_id,
    epoch_number,
    training_loss,
    validation_loss,
    vocabulary_coverage
)
SELECT
    model_id,
    2,
    0.615,
    0.722,
    0.98
FROM embedding_models
WHERE model_name = 'glove_v1';

-- ------------------------------------------------------------
-- DEMONSTRATION EMBEDDINGS
-- These values are illustrative database fixtures, not trained
-- model output. A production trainer inserts actual vectors.
-- ------------------------------------------------------------

INSERT INTO embedding_vectors (
    model_id,
    vocabulary_id,
    representation,
    vector_values,
    context_key
)
SELECT
    m.model_id,
    v.vocabulary_id,
    'STATIC',
    ARRAY[
        0.12, 0.23, 0.31, 0.44, 0.52,
        0.11, 0.19, 0.28, 0.37, 0.48,
        0.56, 0.62, 0.71, 0.83, 0.91,
        0.14, 0.24, 0.34, 0.45, 0.55,
        0.65, 0.75, 0.85, 0.95, 0.16,
        0.26, 0.36, 0.46, 0.57, 0.67,
        0.77, 0.87, 0.97, 0.18, 0.29,
        0.39, 0.49, 0.59, 0.69, 0.79,
        0.89, 0.99, 0.21, 0.32, 0.42,
        0.53, 0.63, 0.73, 0.84, 0.94
    ]::REAL[],
    ''
FROM embedding_models m
JOIN vocabulary v ON v.corpus_id = m.corpus_id
WHERE m.model_name = 'glove_v1'
  AND v.token = 'king';

-- ------------------------------------------------------------
-- EXAMPLE INVALID OPERATION
-- Uncomment to test dimension validation:
--
-- INSERT INTO embedding_vectors (
--     model_id, vocabulary_id, representation, vector_values
-- )
-- SELECT m.model_id, v.vocabulary_id, 'STATIC',
--        ARRAY[0.1, 0.2]::REAL[]
-- FROM embedding_models m
-- JOIN vocabulary v ON v.corpus_id = m.corpus_id
-- WHERE m.model_name = 'glove_v1'
-- LIMIT 1;
--
-- The trigger rejects this because the expected dimension is 50.
-- ------------------------------------------------------------

-- Complete the training experiment.
UPDATE embedding_models
SET status = 'COMPLETED'
WHERE model_name = 'glove_v1';

-- ------------------------------------------------------------
-- QUERY 1: VOCABULARY RETRIEVAL
-- ------------------------------------------------------------

SELECT *
FROM vocabulary_statistics
WHERE corpus_name = 'semantic_learning_corpus'
ORDER BY frequency DESC, token
LIMIT 20;

-- ------------------------------------------------------------
-- QUERY 2: WORD FREQUENCY AND COVERAGE
-- ------------------------------------------------------------

SELECT
    c.corpus_name,
    COUNT(DISTINCT d.document_id) AS documents,
    COUNT(DISTINCT v.vocabulary_id) AS vocabulary_size,
    SUM(v.frequency) AS total_token_frequency
FROM corpora c
LEFT JOIN documents d ON d.corpus_id = c.corpus_id
LEFT JOIN vocabulary v ON v.corpus_id = c.corpus_id
GROUP BY c.corpus_id, c.corpus_name;

-- ------------------------------------------------------------
-- QUERY 3: TOP CO-OCCURRING WORDS
-- ------------------------------------------------------------

SELECT
    center.token AS center_word,
    context.token AS context_word,
    cc.cooccurrence_count
FROM cooccurrence_counts cc
JOIN vocabulary center
    ON center.vocabulary_id = cc.center_vocabulary_id
JOIN vocabulary context
    ON context.vocabulary_id = cc.context_vocabulary_id
JOIN corpora c ON c.corpus_id = cc.corpus_id
WHERE c.corpus_name = 'semantic_learning_corpus'
ORDER BY cc.cooccurrence_count DESC
LIMIT 20;

-- ------------------------------------------------------------
-- QUERY 4: GLOVE WEIGHTING EVALUATION
-- ------------------------------------------------------------

SELECT
    center.token AS center_word,
    context.token AS context_word,
    cc.cooccurrence_count,
    glove_weight(
        cc.cooccurrence_count::DOUBLE PRECISION
    ) AS weighting_factor
FROM cooccurrence_counts cc
JOIN vocabulary center
    ON center.vocabulary_id = cc.center_vocabulary_id
JOIN vocabulary context
    ON context.vocabulary_id = cc.context_vocabulary_id
ORDER BY weighting_factor DESC
LIMIT 20;

-- ------------------------------------------------------------
-- QUERY 5: TRAINING PERFORMANCE
-- ------------------------------------------------------------

SELECT *
FROM model_training_report
ORDER BY model_name;

-- ------------------------------------------------------------
-- QUERY 6: TRAINING LOSS BY EPOCH
-- ------------------------------------------------------------

SELECT
    m.model_name,
    tm.epoch_number,
    tm.training_loss,
    tm.validation_loss,
    tm.vocabulary_coverage
FROM training_metrics tm
JOIN embedding_models m
    ON m.model_id = tm.model_id
ORDER BY m.model_name, tm.epoch_number;

-- ------------------------------------------------------------
-- QUERY 7: MODEL ELIGIBILITY
-- A model is eligible for deployment when training is complete,
-- at least one vector is available and training metrics exist.
-- ------------------------------------------------------------

SELECT
    m.model_name,
    m.architecture,
    m.status,
    COUNT(DISTINCT ev.embedding_id) AS stored_vectors,
    COUNT(DISTINCT tm.metric_id) AS recorded_epochs,
    CASE
        WHEN m.status = 'COMPLETED'
         AND COUNT(DISTINCT ev.embedding_id) > 0
         AND COUNT(DISTINCT tm.metric_id) > 0
        THEN TRUE
        ELSE FALSE
    END AS deployment_eligible
FROM embedding_models m
LEFT JOIN embedding_vectors ev
    ON ev.model_id = m.model_id
LEFT JOIN training_metrics tm
    ON tm.model_id = m.model_id
GROUP BY
    m.model_id,
    m.model_name,
    m.architecture,
    m.status;

-- ------------------------------------------------------------
-- QUERY 8: STATIC AND CONTEXTUAL REPRESENTATIONS
-- ------------------------------------------------------------

SELECT
    m.model_name,
    v.token,
    ev.representation,
    ev.context_key,
    cardinality(ev.vector_values) AS vector_dimension
FROM embedding_vectors ev
JOIN embedding_models m ON m.model_id = ev.model_id
JOIN vocabulary v ON v.vocabulary_id = ev.vocabulary_id
ORDER BY m.model_name, v.token;

-- ------------------------------------------------------------
-- QUERY 9: DATA QUALITY VALIDATION
-- ------------------------------------------------------------

SELECT
    'Documents without tokens' AS validation,
    COUNT(*) AS invalid_records
FROM documents
WHERE token_count = 0

UNION ALL

SELECT
    'Vocabulary entries without document frequency',
    COUNT(*)
FROM vocabulary
WHERE document_frequency = 0

UNION ALL

SELECT
    'Models without training configuration',
    COUNT(*)
FROM embedding_models
WHERE dimension < 2
   OR epochs < 1
   OR window_size < 1;

COMMIT;
