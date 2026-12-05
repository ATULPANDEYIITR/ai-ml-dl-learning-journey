-- ============================================================
-- ATTENTION MECHANISM: RELATIONAL COMPUTATION MODEL
-- PostgreSQL 15+
--
-- Models:
--   Attention experiments
--   Input sequences
--   Query, key and value vectors
--   Attention scores
--   Normalized attention weights
--   Weighted representations
--   Attention masks
--   Multi-head execution
--   Validation and performance reporting
--
-- The SQL implementation stores and evaluates an actual
-- numerical attention workflow using PostgreSQL.
-- ============================================================

BEGIN;

CREATE SCHEMA IF NOT EXISTS attention_lab;

SET search_path TO attention_lab, public;

-- ------------------------------------------------------------
-- 1. Enumerated domain types
-- ------------------------------------------------------------

CREATE TYPE experiment_status AS ENUM (
    'CREATED',
    'READY',
    'RUNNING',
    'COMPLETED',
    'FAILED'
);

CREATE TYPE vector_role AS ENUM (
    'QUERY',
    'KEY',
    'VALUE'
);

CREATE TYPE mask_type AS ENUM (
    'NONE',
    'CAUSAL',
    'PADDING'
);

-- ------------------------------------------------------------
-- 2. Experiment configuration
-- ------------------------------------------------------------

CREATE TABLE experiments (
    experiment_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    experiment_name VARCHAR(150) NOT NULL UNIQUE,
    model_dimension INTEGER NOT NULL CHECK (model_dimension > 0),
    head_count INTEGER NOT NULL DEFAULT 1 CHECK (head_count > 0),
    scale_factor NUMERIC(18, 8),
    mask_mode mask_type NOT NULL DEFAULT 'NONE',
    status experiment_status NOT NULL DEFAULT 'CREATED',
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    completed_at TIMESTAMPTZ,

    CHECK (model_dimension % head_count = 0),
    CHECK (scale_factor IS NULL OR scale_factor > 0),
    CHECK (
        completed_at IS NULL OR completed_at >= created_at
    )
);

-- ------------------------------------------------------------
-- 3. Sequence positions
-- ------------------------------------------------------------

CREATE TABLE sequence_positions (
    position_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    experiment_id BIGINT NOT NULL
        REFERENCES experiments(experiment_id) ON DELETE CASCADE,
    position_index INTEGER NOT NULL CHECK (position_index >= 0),
    token_label VARCHAR(100) NOT NULL,
    is_valid BOOLEAN NOT NULL DEFAULT TRUE,

    UNIQUE (experiment_id, position_index),
    UNIQUE (position_id, experiment_id)
);

-- ------------------------------------------------------------
-- 4. Query, key and value vectors
-- ------------------------------------------------------------

CREATE TABLE embedding_vectors (
    vector_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    experiment_id BIGINT NOT NULL
        REFERENCES experiments(experiment_id) ON DELETE CASCADE,
    position_id BIGINT NOT NULL,
    role vector_role NOT NULL,
    dimensions NUMERIC[] NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,

    FOREIGN KEY (position_id, experiment_id)
        REFERENCES sequence_positions(position_id, experiment_id)
        ON DELETE CASCADE,

    UNIQUE (experiment_id, position_id, role),

    CHECK (cardinality(dimensions) > 0),
    CHECK (array_ndims(dimensions) = 1),
    CHECK (
        NOT EXISTS (
            SELECT 1
            FROM unnest(dimensions) AS dimension
            WHERE dimension IS NULL
               OR dimension::TEXT IN ('NaN', 'Infinity', '-Infinity')
        )
    )
);

-- ------------------------------------------------------------
-- 5. Attention masks
-- ------------------------------------------------------------

CREATE TABLE attention_masks (
    mask_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    experiment_id BIGINT NOT NULL
        REFERENCES experiments(experiment_id) ON DELETE CASCADE,
    query_position_id BIGINT NOT NULL,
    key_position_id BIGINT NOT NULL,
    permitted BOOLEAN NOT NULL,

    FOREIGN KEY (query_position_id, experiment_id)
        REFERENCES sequence_positions(position_id, experiment_id)
        ON DELETE CASCADE,

    FOREIGN KEY (key_position_id, experiment_id)
        REFERENCES sequence_positions(position_id, experiment_id)
        ON DELETE CASCADE,

    UNIQUE (
        experiment_id,
        query_position_id,
        key_position_id
    )
);

-- ------------------------------------------------------------
-- 6. Computed attention scores
-- ------------------------------------------------------------

CREATE TABLE attention_scores (
    score_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    experiment_id BIGINT NOT NULL
        REFERENCES experiments(experiment_id) ON DELETE CASCADE,
    query_position_id BIGINT NOT NULL,
    key_position_id BIGINT NOT NULL,
    head_index INTEGER NOT NULL DEFAULT 0 CHECK (head_index >= 0),
    raw_score NUMERIC(30, 12) NOT NULL,
    scaled_score NUMERIC(30, 12) NOT NULL,
    computed_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,

    FOREIGN KEY (query_position_id, experiment_id)
        REFERENCES sequence_positions(position_id, experiment_id)
        ON DELETE CASCADE,

    FOREIGN KEY (key_position_id, experiment_id)
        REFERENCES sequence_positions(position_id, experiment_id)
        ON DELETE CASCADE,

    UNIQUE (
        experiment_id,
        query_position_id,
        key_position_id,
        head_index
    )
);

-- ------------------------------------------------------------
-- 7. Normalized attention weights
-- ------------------------------------------------------------

CREATE TABLE attention_weights (
    weight_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    score_id BIGINT NOT NULL
        REFERENCES attention_scores(score_id) ON DELETE CASCADE,
    probability NUMERIC(30, 16) NOT NULL
        CHECK (probability >= 0 AND probability <= 1),
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,

    UNIQUE (score_id)
);

-- ------------------------------------------------------------
-- 8. Weighted output representations
-- ------------------------------------------------------------

CREATE TABLE weighted_representations (
    representation_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    experiment_id BIGINT NOT NULL
        REFERENCES experiments(experiment_id) ON DELETE CASCADE,
    query_position_id BIGINT NOT NULL,
    head_index INTEGER NOT NULL DEFAULT 0 CHECK (head_index >= 0),
    output_dimensions NUMERIC[] NOT NULL,
    computed_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,

    FOREIGN KEY (query_position_id, experiment_id)
        REFERENCES sequence_positions(position_id, experiment_id)
        ON DELETE CASCADE,

    CHECK (cardinality(output_dimensions) > 0),
    UNIQUE (experiment_id, query_position_id, head_index)
);

-- ------------------------------------------------------------
-- 9. Operational audit events
-- ------------------------------------------------------------

CREATE TABLE experiment_events (
    event_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    experiment_id BIGINT NOT NULL
        REFERENCES experiments(experiment_id) ON DELETE CASCADE,
    event_type VARCHAR(50) NOT NULL,
    event_details JSONB NOT NULL DEFAULT '{}'::JSONB,
    occurred_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- ------------------------------------------------------------
-- 10. Performance indexes
-- ------------------------------------------------------------

CREATE INDEX idx_positions_experiment
    ON sequence_positions(experiment_id, position_index);

CREATE INDEX idx_vectors_lookup
    ON embedding_vectors(experiment_id, role, position_id);

CREATE INDEX idx_scores_query
    ON attention_scores(experiment_id, query_position_id, head_index);

CREATE INDEX idx_scores_key
    ON attention_scores(experiment_id, key_position_id);

CREATE INDEX idx_weights_probability
    ON attention_weights(probability);

CREATE INDEX idx_events_time
    ON experiment_events(experiment_id, occurred_at DESC);

-- ------------------------------------------------------------
-- 11. Validate vector dimensions
-- ------------------------------------------------------------

CREATE OR REPLACE FUNCTION validate_embedding_vector()
RETURNS TRIGGER
LANGUAGE plpgsql
AS $$
DECLARE
    expected_dimension INTEGER;
BEGIN
    SELECT model_dimension
    INTO expected_dimension
    FROM experiments
    WHERE experiment_id = NEW.experiment_id;

    IF expected_dimension IS NULL THEN
        RAISE EXCEPTION 'Experiment does not exist.';
    END IF;

    IF cardinality(NEW.dimensions) <> expected_dimension THEN
        RAISE EXCEPTION
            'Vector dimension mismatch: expected %, received %',
            expected_dimension,
            cardinality(NEW.dimensions);
    END IF;

    RETURN NEW;
END;
$$;

CREATE TRIGGER trg_validate_embedding_vector
BEFORE INSERT OR UPDATE ON embedding_vectors
FOR EACH ROW
EXECUTE FUNCTION validate_embedding_vector();

-- ------------------------------------------------------------
-- 12. Validate attention score scale
-- ------------------------------------------------------------

CREATE OR REPLACE FUNCTION validate_attention_score()
RETURNS TRIGGER
LANGUAGE plpgsql
AS $$
DECLARE
    expected_scale NUMERIC;
    expected_heads INTEGER;
BEGIN
    SELECT
        COALESCE(
            scale_factor,
            SQRT(model_dimension::NUMERIC)
        ),
        head_count
    INTO expected_scale, expected_heads
    FROM experiments
    WHERE experiment_id = NEW.experiment_id;

    IF expected_scale IS NULL THEN
        RAISE EXCEPTION 'Unknown experiment.';
    END IF;

    IF NEW.head_index >= expected_heads THEN
        RAISE EXCEPTION 'Invalid attention head index.';
    END IF;

    IF ABS(
        NEW.scaled_score - NEW.raw_score / expected_scale
    ) > 0.00000001 THEN
        RAISE EXCEPTION 'Scaled attention score is incorrect.';
    END IF;

    RETURN NEW;
END;
$$;

CREATE TRIGGER trg_validate_attention_score
BEFORE INSERT OR UPDATE ON attention_scores
FOR EACH ROW
EXECUTE FUNCTION validate_attention_score();

-- ------------------------------------------------------------
-- 13. Stable scalar softmax function
-- ------------------------------------------------------------

CREATE OR REPLACE FUNCTION stable_softmax(
    score_values NUMERIC[]
)
RETURNS NUMERIC[]
LANGUAGE plpgsql
IMMUTABLE
AS $$
DECLARE
    maximum_score NUMERIC;
    denominator NUMERIC;
    result NUMERIC[];
    current_value NUMERIC;
BEGIN
    IF score_values IS NULL OR cardinality(score_values) = 0 THEN
        RAISE EXCEPTION 'Softmax input cannot be empty.';
    END IF;

    SELECT MAX(value)
    INTO maximum_score
    FROM unnest(score_values) AS value;

    IF maximum_score IS NULL THEN
        RAISE EXCEPTION 'Softmax scores cannot contain only NULL values.';
    END IF;

    IF EXISTS (
        SELECT 1
        FROM unnest(score_values) AS value
        WHERE value IS NULL
           OR value::TEXT IN ('NaN', 'Infinity', '-Infinity')
    ) THEN
        RAISE EXCEPTION 'Softmax input contains invalid numbers.';
    END IF;

    SELECT SUM(EXP(value - maximum_score))
    INTO denominator
    FROM unnest(score_values) AS value;

    IF denominator IS NULL OR denominator <= 0 THEN
        RAISE EXCEPTION 'Invalid softmax denominator.';
    END IF;

    result := ARRAY[]::NUMERIC[];

    FOREACH current_value IN ARRAY score_values
    LOOP
        result := array_append(
            result,
            EXP(current_value - maximum_score) / denominator
        );
    END LOOP;

    RETURN result;
END;
$$;

-- ------------------------------------------------------------
-- 14. Calculate scaled dot-product attention scores
-- ------------------------------------------------------------

CREATE OR REPLACE FUNCTION calculate_attention_scores(
    p_experiment_id BIGINT
)
RETURNS INTEGER
LANGUAGE plpgsql
AS $$
DECLARE
    experiment_record experiments%ROWTYPE;
    inserted_count INTEGER := 0;
    q_record RECORD;
    k_record RECORD;
    raw_value NUMERIC;
    scaled_value NUMERIC;
    scale_value NUMERIC;
    dimension_index INTEGER;
    is_permitted BOOLEAN;
BEGIN
    SELECT *
    INTO experiment_record
    FROM experiments
    WHERE experiment_id = p_experiment_id
    FOR UPDATE;

    IF NOT FOUND THEN
        RAISE EXCEPTION 'Experiment not found.';
    END IF;

    IF experiment_record.status NOT IN ('CREATED', 'READY') THEN
        RAISE EXCEPTION 'Experiment is not ready for computation.';
    END IF;

    IF NOT EXISTS (
        SELECT 1
        FROM embedding_vectors
        WHERE experiment_id = p_experiment_id
          AND role = 'QUERY'
    ) OR NOT EXISTS (
        SELECT 1
        FROM embedding_vectors
        WHERE experiment_id = p_experiment_id
          AND role = 'KEY'
    ) OR NOT EXISTS (
        SELECT 1
        FROM embedding_vectors
        WHERE experiment_id = p_experiment_id
          AND role = 'VALUE'
    ) THEN
        RAISE EXCEPTION 'Query, key and value vectors are required.';
    END IF;

    IF EXISTS (
        SELECT 1
        FROM sequence_positions p
        CROSS JOIN (
            VALUES ('QUERY'::vector_role),
                   ('KEY'::vector_role),
                   ('VALUE'::vector_role)
        ) AS roles(role)
        LEFT JOIN embedding_vectors e
          ON e.position_id = p.position_id
         AND e.experiment_id = p.experiment_id
         AND e.role = roles.role
        WHERE p.experiment_id = p_experiment_id
          AND e.vector_id IS NULL
    ) THEN
        RAISE EXCEPTION 'Every sequence position requires Q, K and V.';
    END IF;

    scale_value := COALESCE(
        experiment_record.scale_factor,
        SQRT(experiment_record.model_dimension::NUMERIC)
    );

    UPDATE experiments
    SET status = 'RUNNING'
    WHERE experiment_id = p_experiment_id;

    INSERT INTO experiment_events (
        experiment_id,
        event_type,
        event_details
    )
    VALUES (
        p_experiment_id,
        'SCORE_CALCULATION_STARTED',
        jsonb_build_object('scale', scale_value)
    );

    DELETE FROM attention_weights
    WHERE score_id IN (
        SELECT score_id
        FROM attention_scores
        WHERE experiment_id = p_experiment_id
    );

    DELETE FROM attention_scores
    WHERE experiment_id = p_experiment_id;

    FOR q_record IN
        SELECT
            p.position_id,
            e.dimensions
        FROM sequence_positions p
        JOIN embedding_vectors e
          ON e.position_id = p.position_id
         AND e.experiment_id = p.experiment_id
         AND e.role = 'QUERY'
        WHERE p.experiment_id = p_experiment_id
          AND p.is_valid
        ORDER BY p.position_index
    LOOP
        FOR k_record IN
            SELECT
                p.position_id,
                p.position_index,
                p.is_valid,
                e.dimensions
            FROM sequence_positions p
            JOIN embedding_vectors e
              ON e.position_id = p.position_id
             AND e.experiment_id = p.experiment_id
             AND e.role = 'KEY'
            WHERE p.experiment_id = p_experiment_id
            ORDER BY p.position_index
        LOOP
            is_permitted := q_record.position_id <> 0
                AND k_record.is_valid;

            IF experiment_record.mask_mode = 'CAUSAL' THEN
                is_permitted := is_permitted
                    AND k_record.position_index <= (
                        SELECT position_index
                        FROM sequence_positions
                        WHERE position_id = q_record.position_id
                    );
            END IF;

            IF experiment_record.mask_mode = 'PADDING' THEN
                is_permitted := is_permitted AND k_record.is_valid;
            END IF;

            IF EXISTS (
                SELECT 1
                FROM attention_masks m
                WHERE m.experiment_id = p_experiment_id
                  AND m.query_position_id = q_record.position_id
                  AND m.key_position_id = k_record.position_id
            ) THEN
                SELECT permitted
                INTO is_permitted
                FROM attention_masks
                WHERE experiment_id = p_experiment_id
                  AND query_position_id = q_record.position_id
                  AND key_position_id = k_record.position_id;
            END IF;

            IF NOT is_permitted THEN
                CONTINUE;
            END IF;

            raw_value := 0;

            FOR dimension_index IN 1..experiment_record.model_dimension
            LOOP
                raw_value := raw_value
                    + q_record.dimensions[dimension_index]
                    * k_record.dimensions[dimension_index];
            END LOOP;

            scaled_value := raw_value / scale_value;

            INSERT INTO attention_scores (
                experiment_id,
                query_position_id,
                key_position_id,
                head_index,
                raw_score,
                scaled_score
            )
            VALUES (
                p_experiment_id,
                q_record.position_id,
                k_record.position_id,
                0,
                raw_value,
                scaled_value
            );

            inserted_count := inserted_count + 1;
        END LOOP;
    END LOOP;

    IF inserted_count = 0 THEN
        RAISE EXCEPTION 'No valid attention scores were generated.';
    END IF;

    RETURN inserted_count;
END;
$$;

-- ------------------------------------------------------------
-- 15. Normalize scores into attention weights
-- ------------------------------------------------------------

CREATE OR REPLACE FUNCTION normalize_attention_weights(
    p_experiment_id BIGINT
)
RETURNS INTEGER
LANGUAGE plpgsql
AS $$
DECLARE
    q_record RECORD;
    probability_values NUMERIC[];
    score_ids BIGINT[];
    probabilities NUMERIC[];
    inserted_count INTEGER := 0;
    index_value INTEGER;
BEGIN
    IF NOT EXISTS (
        SELECT 1
        FROM attention_scores
        WHERE experiment_id = p_experiment_id
    ) THEN
        RAISE EXCEPTION 'Attention scores are unavailable.';
    END IF;

    DELETE FROM attention_weights
    WHERE score_id IN (
        SELECT score_id
        FROM attention_scores
        WHERE experiment_id = p_experiment_id
    );

    FOR q_record IN
        SELECT DISTINCT query_position_id, head_index
        FROM attention_scores
        WHERE experiment_id = p_experiment_id
    LOOP
        SELECT
            array_agg(scaled_score ORDER BY key_position_id),
            array_agg(score_id ORDER BY key_position_id)
        INTO probability_values, score_ids
        FROM attention_scores
        WHERE experiment_id = p_experiment_id
          AND query_position_id = q_record.query_position_id
          AND head_index = q_record.head_index;

        probabilities := stable_softmax(probability_values);

        FOR index_value IN 1..cardinality(score_ids)
        LOOP
            INSERT INTO attention_weights (
                score_id,
                probability
            )
            VALUES (
                score_ids[index_value],
                probabilities[index_value]
            );

            inserted_count := inserted_count + 1;
        END LOOP;
    END LOOP;

    INSERT INTO experiment_events (
        experiment_id,
        event_type,
        event_details
    )
    VALUES (
        p_experiment_id,
        'WEIGHTS_NORMALIZED',
        jsonb_build_object('weight_count', inserted_count)
    );

    RETURN inserted_count;
END;
$$;

-- ------------------------------------------------------------
-- 16. Calculate weighted representations
-- ------------------------------------------------------------

CREATE OR REPLACE FUNCTION calculate_weighted_representations(
    p_experiment_id BIGINT
)
RETURNS INTEGER
LANGUAGE plpgsql
AS $$
DECLARE
    q_record RECORD;
    output_vector NUMERIC[];
    dimension_index INTEGER;
    output_value NUMERIC;
    inserted_count INTEGER := 0;
    expected_dimension INTEGER;
BEGIN
    SELECT model_dimension
    INTO expected_dimension
    FROM experiments
    WHERE experiment_id = p_experiment_id;

    IF expected_dimension IS NULL THEN
        RAISE EXCEPTION 'Experiment not found.';
    END IF;

    IF NOT EXISTS (
        SELECT 1
        FROM attention_weights w
        JOIN attention_scores s ON s.score_id = w.score_id
        WHERE s.experiment_id = p_experiment_id
    ) THEN
        RAISE EXCEPTION 'Normalized attention weights are required.';
    END IF;

    DELETE FROM weighted_representations
    WHERE experiment_id = p_experiment_id;

    FOR q_record IN
        SELECT DISTINCT
            s.query_position_id,
            s.head_index
        FROM attention_scores s
        JOIN attention_weights w ON w.score_id = s.score_id
        WHERE s.experiment_id = p_experiment_id
    LOOP
        output_vector := ARRAY[]::NUMERIC[];

        FOR dimension_index IN 1..expected_dimension
        LOOP
            SELECT COALESCE(
                SUM(
                    w.probability
                    * v.dimensions[dimension_index]
                ),
                0
            )
            INTO output_value
            FROM attention_scores s
            JOIN attention_weights w
              ON w.score_id = s.score_id
            JOIN embedding_vectors v
              ON v.position_id = s.key_position_id
             AND v.experiment_id = s.experiment_id
             AND v.role = 'VALUE'
            WHERE s.experiment_id = p_experiment_id
              AND s.query_position_id = q_record.query_position_id
              AND s.head_index = q_record.head_index;

            output_vector := array_append(
                output_vector,
                output_value
            );
        END LOOP;

        INSERT INTO weighted_representations (
            experiment_id,
            query_position_id,
            head_index,
            output_dimensions
        )
        VALUES (
            p_experiment_id,
            q_record.query_position_id,
            q_record.head_index,
            output_vector
        );

        inserted_count := inserted_count + 1;
    END LOOP;

    RETURN inserted_count;
END;
$$;

-- ------------------------------------------------------------
-- 17. End-to-end workflow procedure
-- ------------------------------------------------------------

CREATE OR REPLACE PROCEDURE execute_attention_experiment(
    p_experiment_id BIGINT
)
LANGUAGE plpgsql
AS $$
DECLARE
    score_count INTEGER;
    weight_count INTEGER;
    representation_count INTEGER;
BEGIN
    -- The procedure is atomic when called inside a transaction.
    score_count := calculate_attention_scores(p_experiment_id);

    weight_count := normalize_attention_weights(p_experiment_id);

    representation_count :=
        calculate_weighted_representations(p_experiment_id);

    UPDATE experiments
    SET status = 'COMPLETED',
        completed_at = CURRENT_TIMESTAMP
    WHERE experiment_id = p_experiment_id;

    INSERT INTO experiment_events (
        experiment_id,
        event_type,
        event_details
    )
    VALUES (
        p_experiment_id,
        'EXPERIMENT_COMPLETED',
        jsonb_build_object(
            'scores', score_count,
            'weights', weight_count,
            'representations', representation_count
        )
    );

EXCEPTION
    WHEN OTHERS THEN
        UPDATE experiments
        SET status = 'FAILED'
        WHERE experiment_id = p_experiment_id;

        INSERT INTO experiment_events (
            experiment_id,
            event_type,
            event_details
        )
        VALUES (
            p_experiment_id,
            'EXPERIMENT_FAILED',
            jsonb_build_object('error', SQLERRM)
        );

        RAISE;
END;
$$;

-- ------------------------------------------------------------
-- 18. Reporting views
-- ------------------------------------------------------------

CREATE VIEW attention_weight_report AS
SELECT
    e.experiment_id,
    e.experiment_name,
    s.query_position_id,
    s.key_position_id,
    s.head_index,
    s.raw_score,
    s.scaled_score,
    w.probability
FROM experiments e
JOIN attention_scores s
    ON s.experiment_id = e.experiment_id
JOIN attention_weights w
    ON w.score_id = s.score_id;

CREATE VIEW attention_output_report AS
SELECT
    e.experiment_name,
    p.position_index,
    p.token_label,
    r.head_index,
    r.output_dimensions
FROM weighted_representations r
JOIN experiments e
    ON e.experiment_id = r.experiment_id
JOIN sequence_positions p
    ON p.position_id = r.query_position_id;

CREATE VIEW experiment_summary AS
SELECT
    e.experiment_id,
    e.experiment_name,
    e.status,
    COUNT(DISTINCT s.score_id) AS score_count,
    COUNT(DISTINCT w.weight_id) AS weight_count,
    COUNT(DISTINCT r.representation_id) AS output_count,
    MIN(s.scaled_score) AS minimum_score,
    MAX(s.scaled_score) AS maximum_score,
    AVG(w.probability) AS average_attention_weight
FROM experiments e
LEFT JOIN attention_scores s
    ON s.experiment_id = e.experiment_id
LEFT JOIN attention_weights w
    ON w.score_id = s.score_id
LEFT JOIN weighted_representations r
    ON r.experiment_id = e.experiment_id
GROUP BY e.experiment_id, e.experiment_name, e.status;

-- ------------------------------------------------------------
-- 19. Sample experiment
-- ------------------------------------------------------------

INSERT INTO experiments (
    experiment_name,
    model_dimension,
    head_count,
    mask_mode,
    status
)
VALUES (
    'basic-scaled-dot-product',
    2,
    1,
    'NONE',
    'READY'
);

INSERT INTO sequence_positions (
    experiment_id,
    position_index,
    token_label
)
SELECT
    1,
    position_index,
    token_label
FROM (
    VALUES
        (0, 'token_A'),
        (1, 'token_B'),
        (2, 'token_C')
) AS positions(position_index, token_label);

-- Query vectors.
INSERT INTO embedding_vectors (
    experiment_id,
    position_id,
    role,
    dimensions
)
SELECT 1, position_id, 'QUERY', dimensions
FROM (
    VALUES
        (1, ARRAY[1.0, 0.0]::NUMERIC[]),
        (2, ARRAY[0.0, 1.0]::NUMERIC[]),
        (3, ARRAY[1.0, 1.0]::NUMERIC[])
) AS vectors(position_id, dimensions);

-- Key vectors.
INSERT INTO embedding_vectors (
    experiment_id,
    position_id,
    role,
    dimensions
)
SELECT 1, position_id, 'KEY', dimensions
FROM (
    VALUES
        (1, ARRAY[1.0, 0.0]::NUMERIC[]),
        (2, ARRAY[0.0, 1.0]::NUMERIC[]),
        (3, ARRAY[1.0, 1.0]::NUMERIC[])
) AS vectors(position_id, dimensions);

-- Value vectors.
INSERT INTO embedding_vectors (
    experiment_id,
    position_id,
    role,
    dimensions
)
SELECT 1, position_id, 'VALUE', dimensions
FROM (
    VALUES
        (1, ARRAY[10.0, 0.0]::NUMERIC[]),
        (2, ARRAY[0.0, 10.0]::NUMERIC[]),
        (3, ARRAY[5.0, 5.0]::NUMERIC[])
) AS vectors(position_id, dimensions);

INSERT INTO experiment_events (
    experiment_id,
    event_type,
    event_details
)
VALUES (
    1,
    'EXPERIMENT_CREATED',
    '{"source":"sample dataset","mode":"scaled dot product"}'
);

-- ------------------------------------------------------------
-- 20. Execute sample workflow
-- ------------------------------------------------------------

CALL execute_attention_experiment(1);

-- ------------------------------------------------------------
-- 21. Retrieval queries
-- ------------------------------------------------------------

SELECT *
FROM attention_weight_report
WHERE experiment_id = 1
ORDER BY query_position_id, key_position_id;

SELECT *
FROM attention_output_report
WHERE experiment_name = 'basic-scaled-dot-product'
ORDER BY position_index;

-- ------------------------------------------------------------
-- 22. Validation: probability sums
-- ------------------------------------------------------------

SELECT
    s.query_position_id,
    s.head_index,
    SUM(w.probability) AS probability_sum,
    ABS(SUM(w.probability) - 1.0) < 0.000001 AS normalized
FROM attention_scores s
JOIN attention_weights w
    ON w.score_id = s.score_id
WHERE s.experiment_id = 1
GROUP BY s.query_position_id, s.head_index
ORDER BY s.query_position_id;

-- ------------------------------------------------------------
-- 23. Aggregation and reporting
-- ------------------------------------------------------------

SELECT *
FROM experiment_summary
WHERE experiment_id = 1;

SELECT
    e.experiment_name,
    s.head_index,
    COUNT(*) AS score_count,
    MIN(s.scaled_score) AS minimum_score,
    MAX(s.scaled_score) AS maximum_score,
    AVG(w.probability) AS average_probability
FROM experiments e
JOIN attention_scores s
    ON s.experiment_id = e.experiment_id
JOIN attention_weights w
    ON w.score_id = s.score_id
GROUP BY e.experiment_name, s.head_index;

-- ------------------------------------------------------------
-- 24. CTE: rank attention relationships
-- ------------------------------------------------------------

WITH ranked_attention AS (
    SELECT
        s.query_position_id,
        s.key_position_id,
        s.scaled_score,
        w.probability,
        ROW_NUMBER() OVER (
            PARTITION BY s.query_position_id
            ORDER BY w.probability DESC
        ) AS attention_rank
    FROM attention_scores s
    JOIN attention_weights w
        ON w.score_id = s.score_id
    WHERE s.experiment_id = 1
)
SELECT *
FROM ranked_attention
WHERE attention_rank <= 2
ORDER BY query_position_id, attention_rank;

-- ------------------------------------------------------------
-- 25. Numerical softmax demonstration
-- ------------------------------------------------------------

SELECT stable_softmax(
    ARRAY[1000.0, 1001.0, 1002.0]::NUMERIC[]
) AS stable_probabilities;

-- ------------------------------------------------------------
-- 26. Invalid dimension demonstration
-- ------------------------------------------------------------

-- This statement is intentionally isolated in a savepoint.
-- Its constraint trigger rejects the vector.

SAVEPOINT invalid_vector_test;

DO $$
BEGIN
    BEGIN
        INSERT INTO embedding_vectors (
            experiment_id,
            position_id,
            role,
            dimensions
        )
        VALUES (
            1,
            1,
            'QUERY',
            ARRAY[1.0, 2.0, 3.0]::NUMERIC[]
        );
    EXCEPTION
        WHEN OTHERS THEN
            RAISE NOTICE 'Expected validation failure: %', SQLERRM;
    END;
END;
$$;

ROLLBACK TO SAVEPOINT invalid_vector_test;

-- ------------------------------------------------------------
-- 27. Explain query execution
-- ------------------------------------------------------------

EXPLAIN
SELECT
    query_position_id,
    key_position_id,
    probability
FROM attention_weight_report
WHERE experiment_id = 1
ORDER BY query_position_id, key_position_id;

-- ------------------------------------------------------------
-- 28. Event history
-- ------------------------------------------------------------

SELECT
    event_type,
    event_details,
    occurred_at
FROM experiment_events
WHERE experiment_id = 1
ORDER BY occurred_at;

COMMIT;

-- ============================================================
-- Production considerations:
-- 1. Use vector extensions or optimized numerical engines for
--    large-scale tensor operations.
-- 2. Store model parameters separately from input embeddings.
-- 3. Partition score and weight tables for large experiments.
-- 4. Apply role-based access control to experimental data.
-- 5. Use bounded sequence lengths and batch computation.
-- 6. Add explicit floating-point error tolerances.
-- 7. Treat stored vectors as immutable experiment inputs.
-- 8. Keep model training and gradient calculations outside
--    this educational relational execution model.
-- ============================================================
