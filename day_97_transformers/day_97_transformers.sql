-- ============================================================
-- TRANSFORMER ATTENTION AND POSITIONAL ENCODING DATABASE
-- PostgreSQL 15+
--
-- Models:
--   Transformer configurations
--   Model layers and attention heads
--   Token sequences and embeddings
--   Sinusoidal positional encoding
--   Attention scores and probabilities
--   Multi-head outputs
--   Inference requests and execution states
--   Validation and performance reporting
--
-- Numerical operations use PostgreSQL DOUBLE PRECISION.
-- ============================================================

BEGIN;

CREATE SCHEMA IF NOT EXISTS transformer_lab;

SET search_path TO transformer_lab, public;

-- ------------------------------------------------------------
-- DOMAIN TYPES
-- ------------------------------------------------------------

CREATE TYPE inference_status AS ENUM (
    'QUEUED',
    'RUNNING',
    'COMPLETED',
    'FAILED',
    'CANCELLED'
);

CREATE TYPE attention_mode AS ENUM (
    'BIDIRECTIONAL',
    'CAUSAL'
);

CREATE TYPE layer_type AS ENUM (
    'ENCODER',
    'DECODER',
    'ENCODER_DECODER'
);

-- ------------------------------------------------------------
-- MODEL CONFIGURATION
-- ------------------------------------------------------------

CREATE TABLE transformer_models (
    model_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    model_name VARCHAR(150) NOT NULL UNIQUE,
    model_version VARCHAR(40) NOT NULL,
    d_model INTEGER NOT NULL CHECK (d_model > 0),
    number_of_heads INTEGER NOT NULL CHECK (number_of_heads > 0),
    number_of_layers INTEGER NOT NULL CHECK (
        number_of_layers BETWEEN 1 AND 128
    ),
    maximum_sequence_length INTEGER NOT NULL CHECK (
        maximum_sequence_length > 0
    ),
    feed_forward_dimension INTEGER NOT NULL CHECK (
        feed_forward_dimension > 0
    ),
    dropout_rate DOUBLE PRECISION NOT NULL DEFAULT 0
        CHECK (dropout_rate >= 0 AND dropout_rate < 1),
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    active BOOLEAN NOT NULL DEFAULT TRUE,

    CONSTRAINT valid_head_dimensions CHECK (
        d_model % number_of_heads = 0
    )
);

CREATE TABLE model_layers (
    layer_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    model_id BIGINT NOT NULL REFERENCES transformer_models(model_id)
        ON DELETE CASCADE,
    layer_number INTEGER NOT NULL CHECK (layer_number >= 0),
    component layer_type NOT NULL,
    normalization_enabled BOOLEAN NOT NULL DEFAULT TRUE,
    residual_enabled BOOLEAN NOT NULL DEFAULT TRUE,

    UNIQUE (model_id, layer_number)
);

CREATE TABLE attention_heads (
    head_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    layer_id BIGINT NOT NULL REFERENCES model_layers(layer_id)
        ON DELETE CASCADE,
    head_number INTEGER NOT NULL CHECK (head_number >= 0),
    head_dimension INTEGER NOT NULL CHECK (head_dimension > 0),
    projection_enabled BOOLEAN NOT NULL DEFAULT TRUE,

    UNIQUE (layer_id, head_number)
);

-- ------------------------------------------------------------
-- TOKEN AND EMBEDDING DATA
-- ------------------------------------------------------------

CREATE TABLE token_sequences (
    sequence_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    model_id BIGINT NOT NULL REFERENCES transformer_models(model_id),
    sequence_label VARCHAR(150) NOT NULL,
    token_count INTEGER NOT NULL CHECK (token_count > 0),
    attention_type attention_mode NOT NULL DEFAULT 'BIDIRECTIONAL',
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,

    UNIQUE (sequence_id, model_id)
);

CREATE TABLE tokens (
    token_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    sequence_id BIGINT NOT NULL REFERENCES token_sequences(sequence_id)
        ON DELETE CASCADE,
    position_index INTEGER NOT NULL CHECK (position_index >= 0),
    token_text VARCHAR(500) NOT NULL,
    vocabulary_id INTEGER CHECK (vocabulary_id >= 0),

    UNIQUE (sequence_id, position_index)
);

CREATE TABLE token_embeddings (
    embedding_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    token_id BIGINT NOT NULL REFERENCES tokens(token_id)
        ON DELETE CASCADE,
    dimension_index INTEGER NOT NULL CHECK (dimension_index >= 0),
    embedding_value DOUBLE PRECISION NOT NULL,

    UNIQUE (token_id, dimension_index)
);

CREATE TABLE positional_encodings (
    position_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    model_id BIGINT NOT NULL REFERENCES transformer_models(model_id)
        ON DELETE CASCADE,
    position_index INTEGER NOT NULL CHECK (position_index >= 0),
    dimension_index INTEGER NOT NULL CHECK (dimension_index >= 0),
    encoding_value DOUBLE PRECISION NOT NULL,

    UNIQUE (model_id, position_index, dimension_index)
);

-- ------------------------------------------------------------
-- INFERENCE EXECUTION
-- ------------------------------------------------------------

CREATE TABLE inference_requests (
    request_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    model_id BIGINT NOT NULL REFERENCES transformer_models(model_id),
    sequence_id BIGINT NOT NULL,
    status inference_status NOT NULL DEFAULT 'QUEUED',
    submitted_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    started_at TIMESTAMPTZ,
    completed_at TIMESTAMPTZ,
    error_message TEXT,

    FOREIGN KEY (sequence_id, model_id)
        REFERENCES token_sequences(sequence_id, model_id),

    CONSTRAINT valid_execution_timestamps CHECK (
        completed_at IS NULL
        OR started_at IS NOT NULL
    ),

    CONSTRAINT valid_execution_order CHECK (
        started_at IS NULL
        OR started_at >= submitted_at
    ),

    CONSTRAINT valid_completion_order CHECK (
        completed_at IS NULL
        OR completed_at >= started_at
    ),

    CONSTRAINT valid_error_state CHECK (
        status <> 'FAILED'
        OR error_message IS NOT NULL
    )
);

CREATE TABLE attention_scores (
    score_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    request_id BIGINT NOT NULL REFERENCES inference_requests(request_id)
        ON DELETE CASCADE,
    head_id BIGINT NOT NULL REFERENCES attention_heads(head_id),
    query_position INTEGER NOT NULL CHECK (query_position >= 0),
    key_position INTEGER NOT NULL CHECK (key_position >= 0),
    raw_score DOUBLE PRECISION NOT NULL,
    scaled_score DOUBLE PRECISION NOT NULL,
    masked BOOLEAN NOT NULL DEFAULT FALSE,

    UNIQUE (
        request_id,
        head_id,
        query_position,
        key_position
    )
);

CREATE TABLE attention_probabilities (
    probability_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    request_id BIGINT NOT NULL REFERENCES inference_requests(request_id)
        ON DELETE CASCADE,
    head_id BIGINT NOT NULL REFERENCES attention_heads(head_id),
    query_position INTEGER NOT NULL CHECK (query_position >= 0),
    key_position INTEGER NOT NULL CHECK (key_position >= 0),
    probability DOUBLE PRECISION NOT NULL
        CHECK (probability >= 0 AND probability <= 1),

    UNIQUE (
        request_id,
        head_id,
        query_position,
        key_position
    )
);

CREATE TABLE attention_outputs (
    output_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    request_id BIGINT NOT NULL REFERENCES inference_requests(request_id)
        ON DELETE CASCADE,
    head_id BIGINT NOT NULL REFERENCES attention_heads(head_id),
    token_position INTEGER NOT NULL CHECK (token_position >= 0),
    dimension_index INTEGER NOT NULL CHECK (dimension_index >= 0),
    output_value DOUBLE PRECISION NOT NULL,

    UNIQUE (
        request_id,
        head_id,
        token_position,
        dimension_index
    )
);

-- ------------------------------------------------------------
-- INDEXES
-- ------------------------------------------------------------

CREATE INDEX idx_tokens_sequence_position
    ON tokens(sequence_id, position_index);

CREATE INDEX idx_embeddings_token_dimension
    ON token_embeddings(token_id, dimension_index);

CREATE INDEX idx_positions_model_position
    ON positional_encodings(model_id, position_index);

CREATE INDEX idx_requests_status_submitted
    ON inference_requests(status, submitted_at);

CREATE INDEX idx_scores_request_head_query
    ON attention_scores(request_id, head_id, query_position);

CREATE INDEX idx_probabilities_request_head_query
    ON attention_probabilities(request_id, head_id, query_position);

CREATE INDEX idx_outputs_request_position
    ON attention_outputs(request_id, token_position);

-- ------------------------------------------------------------
-- MODEL VALIDATION
-- ------------------------------------------------------------

CREATE OR REPLACE FUNCTION validate_model_dimensions()
RETURNS TRIGGER
LANGUAGE plpgsql
AS $$
BEGIN
    IF NEW.d_model % NEW.number_of_heads <> 0 THEN
        RAISE EXCEPTION
            'Model dimension % must be divisible by % heads',
            NEW.d_model,
            NEW.number_of_heads;
    END IF;

    IF NEW.feed_forward_dimension < NEW.d_model THEN
        RAISE EXCEPTION
            'Feed-forward dimension must be at least d_model';
    END IF;

    RETURN NEW;
END;
$$;

CREATE TRIGGER trg_validate_model_dimensions
BEFORE INSERT OR UPDATE ON transformer_models
FOR EACH ROW
EXECUTE FUNCTION validate_model_dimensions();

-- ------------------------------------------------------------
-- TOKEN COUNT VALIDATION
-- ------------------------------------------------------------

CREATE OR REPLACE FUNCTION validate_token_position()
RETURNS TRIGGER
LANGUAGE plpgsql
AS $$
DECLARE
    configured_max INTEGER;
BEGIN
    SELECT m.maximum_sequence_length
    INTO configured_max
    FROM token_sequences s
    JOIN transformer_models m ON m.model_id = s.model_id
    WHERE s.sequence_id = NEW.sequence_id;

    IF NOT FOUND THEN
        RAISE EXCEPTION 'Unknown token sequence';
    END IF;

    IF NEW.position_index >= configured_max THEN
        RAISE EXCEPTION
            'Token position exceeds model maximum sequence length';
    END IF;

    RETURN NEW;
END;
$$;

CREATE TRIGGER trg_validate_token_position
BEFORE INSERT OR UPDATE ON tokens
FOR EACH ROW
EXECUTE FUNCTION validate_token_position();

-- ------------------------------------------------------------
-- EMBEDDING DIMENSION VALIDATION
-- ------------------------------------------------------------

CREATE OR REPLACE FUNCTION validate_embedding_dimension()
RETURNS TRIGGER
LANGUAGE plpgsql
AS $$
DECLARE
    expected_dimension INTEGER;
BEGIN
    SELECT m.d_model
    INTO expected_dimension
    FROM tokens t
    JOIN token_sequences s ON s.sequence_id = t.sequence_id
    JOIN transformer_models m ON m.model_id = s.model_id
    WHERE t.token_id = NEW.token_id;

    IF NOT FOUND THEN
        RAISE EXCEPTION 'Unknown token';
    END IF;

    IF NEW.dimension_index >= expected_dimension THEN
        RAISE EXCEPTION 'Embedding dimension exceeds d_model';
    END IF;

    RETURN NEW;
END;
$$;

CREATE TRIGGER trg_validate_embedding_dimension
BEFORE INSERT OR UPDATE ON token_embeddings
FOR EACH ROW
EXECUTE FUNCTION validate_embedding_dimension();

-- ------------------------------------------------------------
-- POSITIONAL ENCODING CALCULATION
-- ------------------------------------------------------------

CREATE OR REPLACE FUNCTION sinusoidal_encoding(
    p_position INTEGER,
    p_dimension INTEGER,
    p_d_model INTEGER
)
RETURNS DOUBLE PRECISION
LANGUAGE plpgsql
IMMUTABLE
STRICT
AS $$
DECLARE
    exponent_value DOUBLE PRECISION;
    angle DOUBLE PRECISION;
BEGIN
    IF p_position < 0 OR p_dimension < 0 OR p_d_model <= 0
       OR p_dimension >= p_d_model THEN
        RAISE EXCEPTION 'Invalid positional encoding dimensions';
    END IF;

    exponent_value :=
        (2.0 * (p_dimension / 2)) / p_d_model;

    angle := p_position / POWER(10000.0, exponent_value);

    IF p_dimension % 2 = 0 THEN
        RETURN SIN(angle);
    END IF;

    RETURN COS(angle);
END;
$$;

CREATE OR REPLACE PROCEDURE generate_positional_encodings(
    p_model_id BIGINT
)
LANGUAGE plpgsql
AS $$
DECLARE
    model_record RECORD;
BEGIN
    SELECT d_model, maximum_sequence_length
    INTO model_record
    FROM transformer_models
    WHERE model_id = p_model_id;

    IF NOT FOUND THEN
        RAISE EXCEPTION 'Model % does not exist', p_model_id;
    END IF;

    INSERT INTO positional_encodings (
        model_id,
        position_index,
        dimension_index,
        encoding_value
    )
    SELECT
        p_model_id,
        positions.position_index,
        dimensions.dimension_index,
        sinusoidal_encoding(
            positions.position_index,
            dimensions.dimension_index,
            model_record.d_model
        )
    FROM generate_series(
        0,
        model_record.maximum_sequence_length - 1
    ) AS positions(position_index)
    CROSS JOIN generate_series(
        0,
        model_record.d_model - 1
    ) AS dimensions(dimension_index)
    ON CONFLICT (
        model_id,
        position_index,
        dimension_index
    )
    DO UPDATE SET
        encoding_value = EXCLUDED.encoding_value;
END;
$$;

-- ------------------------------------------------------------
-- SCALED DOT-PRODUCT ATTENTION
-- ------------------------------------------------------------

CREATE OR REPLACE FUNCTION scaled_attention_score(
    p_query DOUBLE PRECISION[],
    p_key DOUBLE PRECISION[]
)
RETURNS DOUBLE PRECISION
LANGUAGE plpgsql
IMMUTABLE
STRICT
AS $$
DECLARE
    result DOUBLE PRECISION := 0;
    dimension INTEGER;
BEGIN
    IF CARDINALITY(p_query) = 0
       OR CARDINALITY(p_query) <> CARDINALITY(p_key) THEN
        RAISE EXCEPTION 'Query and key vectors must have equal dimensions';
    END IF;

    FOR dimension IN 1..CARDINALITY(p_query) LOOP
        IF NOT (
            p_query[dimension] > '-Infinity'::FLOAT8
            AND p_query[dimension] < 'Infinity'::FLOAT8
            AND p_key[dimension] > '-Infinity'::FLOAT8
            AND p_key[dimension] < 'Infinity'::FLOAT8
        ) THEN
            RAISE EXCEPTION 'Attention vectors must contain finite values';
        END IF;

        result := result
            + p_query[dimension] * p_key[dimension];
    END LOOP;

    RETURN result / SQRT(CARDINALITY(p_query)::DOUBLE PRECISION);
END;
$$;

-- ------------------------------------------------------------
-- SOFTMAX NORMALIZATION
-- ------------------------------------------------------------

CREATE OR REPLACE FUNCTION attention_softmax(
    p_scores DOUBLE PRECISION[]
)
RETURNS DOUBLE PRECISION[]
LANGUAGE plpgsql
IMMUTABLE
STRICT
AS $$
DECLARE
    maximum_value DOUBLE PRECISION;
    denominator DOUBLE PRECISION := 0;
    result DOUBLE PRECISION[] := ARRAY[]::DOUBLE PRECISION[];
    score DOUBLE PRECISION;
BEGIN
    IF CARDINALITY(p_scores) = 0 THEN
        RAISE EXCEPTION 'Softmax requires at least one score';
    END IF;

    IF EXISTS (
        SELECT 1
        FROM UNNEST(p_scores) AS item(score)
        WHERE NOT (
            score > '-Infinity'::FLOAT8
            AND score < 'Infinity'::FLOAT8
        )
    ) THEN
        RAISE EXCEPTION 'Softmax requires finite scores';
    END IF;

    SELECT MAX(value)
    INTO maximum_value
    FROM UNNEST(p_scores) AS item(value);

    FOREACH score IN ARRAY p_scores LOOP
        denominator := denominator
            + EXP(score - maximum_value);
    END LOOP;

    IF denominator <= 0 OR denominator = 'Infinity'::FLOAT8 THEN
        RAISE EXCEPTION 'Softmax normalization failed';
    END IF;

    FOREACH score IN ARRAY p_scores LOOP
        result := ARRAY_APPEND(
            result,
            EXP(score - maximum_value) / denominator
        );
    END LOOP;

    RETURN result;
END;
$$;

-- ------------------------------------------------------------
-- ATTENTION MASK
-- ------------------------------------------------------------

CREATE OR REPLACE FUNCTION causal_attention_allowed(
    p_query_position INTEGER,
    p_key_position INTEGER
)
RETURNS BOOLEAN
LANGUAGE sql
IMMUTABLE
STRICT
AS $$
    SELECT p_key_position <= p_query_position;
$$;

-- ------------------------------------------------------------
-- INFERENCE STATE TRANSITIONS
-- ------------------------------------------------------------

CREATE OR REPLACE FUNCTION enforce_inference_transitions()
RETURNS TRIGGER
LANGUAGE plpgsql
AS $$
BEGIN
    IF TG_OP = 'UPDATE' THEN
        IF OLD.status IN ('COMPLETED', 'FAILED', 'CANCELLED') THEN
            RAISE EXCEPTION
                'Terminal inference states cannot be modified';
        END IF;

        IF OLD.status = 'QUEUED'
           AND NEW.status NOT IN ('QUEUED', 'RUNNING', 'CANCELLED') THEN
            RAISE EXCEPTION 'Invalid queued-state transition';
        END IF;

        IF OLD.status = 'RUNNING'
           AND NEW.status NOT IN ('RUNNING', 'COMPLETED', 'FAILED') THEN
            RAISE EXCEPTION 'Invalid running-state transition';
        END IF;

        IF NEW.status = 'RUNNING'
           AND NEW.started_at IS NULL THEN
            NEW.started_at := CURRENT_TIMESTAMP;
        END IF;

        IF NEW.status IN ('COMPLETED', 'FAILED', 'CANCELLED')
           AND NEW.completed_at IS NULL THEN
            NEW.completed_at := CURRENT_TIMESTAMP;
        END IF;
    END IF;

    RETURN NEW;
END;
$$;

CREATE TRIGGER trg_inference_transitions
BEFORE UPDATE ON inference_requests
FOR EACH ROW
EXECUTE FUNCTION enforce_inference_transitions();

-- ------------------------------------------------------------
-- MODEL STRUCTURE GENERATION
-- ------------------------------------------------------------

CREATE OR REPLACE PROCEDURE initialize_model_structure(
    p_model_id BIGINT
)
LANGUAGE plpgsql
AS $$
DECLARE
    model_record RECORD;
    generated_layer_id BIGINT;
    layer_number INTEGER;
    head_number INTEGER;
BEGIN
    SELECT *
    INTO model_record
    FROM transformer_models
    WHERE model_id = p_model_id;

    IF NOT FOUND THEN
        RAISE EXCEPTION 'Unknown model';
    END IF;

    FOR layer_number IN
        0..model_record.number_of_layers - 1
    LOOP
        INSERT INTO model_layers (
            model_id,
            layer_number,
            component
        )
        VALUES (
            p_model_id,
            layer_number,
            'ENCODER'
        )
        RETURNING layer_id INTO generated_layer_id;

        FOR head_number IN
            0..model_record.number_of_heads - 1
        LOOP
            INSERT INTO attention_heads (
                layer_id,
                head_number,
                head_dimension
            )
            VALUES (
                generated_layer_id,
                head_number,
                model_record.d_model
                    / model_record.number_of_heads
            );
        END LOOP;
    END LOOP;
END;
$$;

-- ------------------------------------------------------------
-- VIEWS
-- ------------------------------------------------------------

CREATE OR REPLACE VIEW model_architecture_report AS
SELECT
    m.model_id,
    m.model_name,
    m.model_version,
    m.d_model,
    m.number_of_heads,
    m.d_model / m.number_of_heads AS head_dimension,
    m.number_of_layers,
    m.feed_forward_dimension,
    COUNT(DISTINCT l.layer_id) AS registered_layers,
    COUNT(DISTINCT h.head_id) AS registered_heads
FROM transformer_models m
LEFT JOIN model_layers l ON l.model_id = m.model_id
LEFT JOIN attention_heads h ON h.layer_id = l.layer_id
GROUP BY m.model_id;

CREATE OR REPLACE VIEW inference_performance_report AS
SELECT
    model_id,
    status,
    COUNT(*) AS request_count,
    AVG(
        EXTRACT(EPOCH FROM (completed_at - started_at)) * 1000
    ) FILTER (
        WHERE completed_at IS NOT NULL
          AND started_at IS NOT NULL
    ) AS average_processing_ms
FROM inference_requests
GROUP BY model_id, status;

CREATE OR REPLACE VIEW attention_distribution_report AS
SELECT
    request_id,
    head_id,
    query_position,
    COUNT(*) AS attended_positions,
    SUM(probability) AS probability_sum,
    MAX(probability) AS maximum_attention,
    AVG(probability) AS average_attention
FROM attention_probabilities
GROUP BY request_id, head_id, query_position;

-- ------------------------------------------------------------
-- SAMPLE MODELS
-- ------------------------------------------------------------

INSERT INTO transformer_models (
    model_name,
    model_version,
    d_model,
    number_of_heads,
    number_of_layers,
    maximum_sequence_length,
    feed_forward_dimension,
    dropout_rate
)
VALUES
(
    'Encoder-Demo',
    '1.0.0',
    8,
    2,
    2,
    128,
    32,
    0.1
),
(
    'Research-Encoder',
    '1.0.0',
    16,
    4,
    4,
    256,
    64,
    0.0
);

CALL initialize_model_structure(1);
CALL initialize_model_structure(2);

CALL generate_positional_encodings(1);
CALL generate_positional_encodings(2);

-- ------------------------------------------------------------
-- SAMPLE TOKEN SEQUENCE
-- ------------------------------------------------------------

INSERT INTO token_sequences (
    model_id,
    sequence_label,
    token_count,
    attention_type
)
VALUES (
    1,
    'Natural-language-example',
    4,
    'BIDIRECTIONAL'
);

INSERT INTO tokens (
    sequence_id,
    position_index,
    token_text,
    vocabulary_id
)
VALUES
(1, 0, 'Transformers', 100),
(1, 1, 'use', 101),
(1, 2, 'attention', 102),
(1, 3, 'mechanisms', 103);

-- Embedding values are illustrative, not trained parameters.
INSERT INTO token_embeddings (
    token_id,
    dimension_index,
    embedding_value
)
SELECT
    t.token_id,
    dimensions.dimension_index,
    values.embedding_value
FROM tokens t
JOIN (
    VALUES
    (0, ARRAY[0.2,0.1,0.4,0.3,0.5,0.2,0.1,0.6]::DOUBLE PRECISION[]),
    (1, ARRAY[0.4,0.3,0.2,0.7,0.1,0.5,0.3,0.2]::DOUBLE PRECISION[]),
    (2, ARRAY[0.6,0.2,0.5,0.1,0.4,0.3,0.7,0.2]::DOUBLE PRECISION[]),
    (3, ARRAY[0.1,0.5,0.3,0.2,0.6,0.4,0.2,0.5]::DOUBLE PRECISION[])
) AS values(position_index, embedding_values)
    ON values.position_index = t.position_index
CROSS JOIN LATERAL UNNEST(values.embedding_values)
    WITH ORDINALITY AS dimensions(embedding_value, dimension_index)
WHERE t.sequence_id = 1;

-- ------------------------------------------------------------
-- SAMPLE INFERENCE REQUESTS
-- ------------------------------------------------------------

INSERT INTO inference_requests (
    model_id,
    sequence_id,
    status
)
VALUES
(1, 1, 'QUEUED');

UPDATE inference_requests
SET status = 'RUNNING'
WHERE request_id = 1;

-- ------------------------------------------------------------
-- SAMPLE ATTENTION HEAD RESULTS
-- ------------------------------------------------------------

INSERT INTO attention_scores (
    request_id,
    head_id,
    query_position,
    key_position,
    raw_score,
    scaled_score,
    masked
)
SELECT
    1,
    h.head_id,
    q.position_index,
    k.position_index,
    0.5 + (q.position_index + k.position_index) * 0.1,
    (0.5 + (q.position_index + k.position_index) * 0.1)
        / SQRT(h.head_dimension::DOUBLE PRECISION),
    FALSE
FROM attention_heads h
JOIN model_layers l ON l.layer_id = h.layer_id
CROSS JOIN tokens q
CROSS JOIN tokens k
WHERE l.model_id = 1
  AND l.layer_number = 0
  AND h.head_number = 0
  AND q.sequence_id = 1
  AND k.sequence_id = 1;

-- Demonstrate a valid attention distribution.
INSERT INTO attention_probabilities (
    request_id,
    head_id,
    query_position,
    key_position,
    probability
)
SELECT
    1,
    h.head_id,
    q.position_index,
    k.position_index,
    CASE
        WHEN q.position_index = 0 THEN 0.25
        WHEN q.position_index = 1 AND k.position_index = 0 THEN 0.60
        WHEN q.position_index = 1 AND k.position_index = 1 THEN 0.40
        WHEN q.position_index = 2 AND k.position_index = 0 THEN 0.20
        WHEN q.position_index = 2 AND k.position_index = 1 THEN 0.30
        WHEN q.position_index = 2 AND k.position_index = 2 THEN 0.50
        WHEN q.position_index = 3 AND k.position_index = 0 THEN 0.10
        WHEN q.position_index = 3 AND k.position_index = 1 THEN 0.20
        WHEN q.position_index = 3 AND k.position_index = 2 THEN 0.30
        ELSE 0.40
    END
FROM attention_heads h
JOIN model_layers l ON l.layer_id = h.layer_id
CROSS JOIN tokens q
CROSS JOIN tokens k
WHERE l.model_id = 1
  AND l.layer_number = 0
  AND h.head_number = 0
  AND q.sequence_id = 1
  AND k.sequence_id = 1
  AND (
      (q.position_index = 0 AND k.position_index = 0)
      OR
      (q.position_index = 1 AND k.position_index <= 1)
      OR
      (q.position_index = 2 AND k.position_index <= 2)
      OR
      (q.position_index = 3 AND k.position_index <= 3)
  );

UPDATE inference_requests
SET status = 'COMPLETED'
WHERE request_id = 1;

COMMIT;

-- ============================================================
-- RETRIEVAL AND VALIDATION QUERIES
-- ============================================================

-- 1. Registered model architectures.
SELECT *
FROM model_architecture_report
ORDER BY model_id;

-- 2. Token embeddings with positional encodings.
SELECT
    t.position_index,
    t.token_text,
    e.dimension_index,
    e.embedding_value,
    p.encoding_value,
    e.embedding_value + p.encoding_value AS encoded_value
FROM tokens t
JOIN token_embeddings e ON e.token_id = t.token_id
JOIN positional_encodings p
    ON p.model_id = 1
   AND p.position_index = t.position_index
   AND p.dimension_index = e.dimension_index
WHERE t.sequence_id = 1
ORDER BY t.position_index, e.dimension_index;

-- 3. Verify embedding completeness.
SELECT
    t.token_id,
    COUNT(e.embedding_id) AS dimensions_present,
    m.d_model AS expected_dimensions,
    COUNT(e.embedding_id) = m.d_model AS valid_embedding
FROM tokens t
JOIN token_sequences s ON s.sequence_id = t.sequence_id
JOIN transformer_models m ON m.model_id = s.model_id
LEFT JOIN token_embeddings e ON e.token_id = t.token_id
GROUP BY t.token_id, m.d_model
ORDER BY t.position_index;

-- 4. Retrieve attention scores.
SELECT
    h.head_number,
    s.query_position,
    s.key_position,
    s.raw_score,
    s.scaled_score,
    s.masked
FROM attention_scores s
JOIN attention_heads h ON h.head_id = s.head_id
WHERE s.request_id = 1
ORDER BY h.head_number, s.query_position, s.key_position;

-- 5. Validate probability normalization.
SELECT
    request_id,
    head_id,
    query_position,
    SUM(probability) AS probability_total,
    ABS(SUM(probability) - 1.0) < 0.000001 AS normalized
FROM attention_probabilities
GROUP BY request_id, head_id, query_position
ORDER BY head_id, query_position;

-- 6. Attention distribution analysis.
SELECT *
FROM attention_distribution_report
ORDER BY head_id, query_position;

-- 7. Causal attention eligibility.
SELECT
    query_position,
    key_position,
    causal_attention_allowed(
        query_position,
        key_position
    ) AS allowed
FROM (
    SELECT q.position_index AS query_position,
           k.position_index AS key_position
    FROM tokens q
    CROSS JOIN tokens k
    WHERE q.sequence_id = 1
      AND k.sequence_id = 1
) positions
ORDER BY query_position, key_position;

-- 8. Demonstrate numerical functions.
SELECT
    sinusoidal_encoding(0, 0, 8) AS position_zero_even,
    sinusoidal_encoding(0, 1, 8) AS position_zero_odd,
    scaled_attention_score(
        ARRAY[1.0, 2.0, 3.0],
        ARRAY[2.0, 3.0, 4.0]
    ) AS scaled_score,
    attention_softmax(ARRAY[1.0, 2.0, 3.0]) AS probabilities;

-- 9. Inference performance.
SELECT *
FROM inference_performance_report
ORDER BY model_id, status;

-- 10. Sequence-level token aggregation using a CTE.
WITH sequence_statistics AS (
    SELECT
        s.sequence_id,
        s.sequence_label,
        COUNT(t.token_id) AS actual_tokens,
        MIN(t.position_index) AS first_position,
        MAX(t.position_index) AS last_position
    FROM token_sequences s
    LEFT JOIN tokens t ON t.sequence_id = s.sequence_id
    GROUP BY s.sequence_id, s.sequence_label
)
SELECT *
FROM sequence_statistics
ORDER BY sequence_id;

-- 11. Identify incomplete embeddings.
SELECT
    t.token_id,
    t.token_text,
    m.d_model,
    COUNT(e.embedding_id) AS available_dimensions
FROM tokens t
JOIN token_sequences s ON s.sequence_id = t.sequence_id
JOIN transformer_models m ON m.model_id = s.model_id
LEFT JOIN token_embeddings e ON e.token_id = t.token_id
GROUP BY t.token_id, t.token_text, m.d_model
HAVING COUNT(e.embedding_id) <> m.d_model;

-- 12. Model positional encoding coverage.
SELECT
    model_id,
    COUNT(*) AS stored_values,
    COUNT(DISTINCT position_index) AS positions,
    COUNT(DISTINCT dimension_index) AS dimensions
FROM positional_encodings
GROUP BY model_id
ORDER BY model_id;

-- ============================================================
-- TRANSACTIONAL WORKFLOW EXAMPLE
-- ============================================================

BEGIN;

-- Lock the request while changing its execution state.
SELECT request_id, status
FROM inference_requests
WHERE request_id = 1
FOR UPDATE;

-- A completed request cannot be restarted.
-- This update intentionally affects no rows.
UPDATE inference_requests
SET status = 'RUNNING'
WHERE request_id = 1
  AND status = 'QUEUED';

COMMIT;

-- ============================================================
-- PERFORMANCE AND SECURITY NOTES
--
-- 1. Attention storage grows quadratically with sequence length.
-- 2. Composite indexes support request/head/query retrieval.
-- 3. DOUBLE PRECISION is suitable for this demonstration,
--    but production inference may use specialized numeric formats.
-- 4. SQL constraints enforce structural integrity.
-- 5. Triggers enforce model dimensions and state transitions.
-- 6. Database permissions should restrict modification of model
--    parameters and inference results.
-- 7. Production deployments should use role-based access control,
--    audit logging, connection limits and query timeouts.
-- 8. The SQL model stores illustrative attention values.
--    It does not train a neural network or execute GPU inference.
-- ============================================================
