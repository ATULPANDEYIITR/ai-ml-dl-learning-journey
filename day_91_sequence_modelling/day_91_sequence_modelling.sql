-- ============================================================
-- SEQUENCE MODELING
-- Sequential Data, Temporal Dependencies and
-- Sequence-to-Sequence Learning
--
-- PostgreSQL 15+
--
-- Implements:
-- 1. Temporal event storage
-- 2. Ordered sequences
-- 3. Sequence datasets
-- 4. Sliding-window generation
-- 5. Chronological dataset partitioning
-- 6. Token vocabularies
-- 7. Encoder-decoder training examples
-- 8. Model versions
-- 9. Predictions
-- 10. Forecast evaluation
-- 11. Temporal integrity constraints
-- 12. Reporting and analytical queries
--
-- Execute in a dedicated learning database.
-- ============================================================

BEGIN;

CREATE SCHEMA IF NOT EXISTS sequence_lab;

SET search_path TO sequence_lab, public;

-- ============================================================
-- 1. DOMAIN TYPES
-- ============================================================

CREATE TYPE sequence_lab.dataset_partition AS ENUM (
    'TRAINING',
    'VALIDATION',
    'TESTING'
);

CREATE TYPE sequence_lab.model_status AS ENUM (
    'CREATED',
    'TRAINING',
    'TRAINED',
    'VALIDATED',
    'DEPLOYED',
    'RETIRED',
    'FAILED'
);

CREATE TYPE sequence_lab.prediction_status AS ENUM (
    'GENERATED',
    'EVALUATED',
    'REJECTED'
);

-- ============================================================
-- 2. SEQUENCE SOURCES
-- ============================================================

CREATE TABLE sequence_lab.sequence_sources (
    source_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    source_name VARCHAR(120) NOT NULL UNIQUE,

    description TEXT,

    source_type VARCHAR(40) NOT NULL,

    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    CONSTRAINT valid_source_type
        CHECK (
            source_type IN (
                'SENSOR',
                'TRANSACTION',
                'TEXT',
                'LOG',
                'FINANCIAL',
                'OTHER'
            )
        )
);

-- ============================================================
-- 3. SEQUENCES
-- ============================================================

CREATE TABLE sequence_lab.sequences (
    sequence_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    source_id BIGINT NOT NULL
        REFERENCES sequence_lab.sequence_sources(source_id),

    sequence_name VARCHAR(150) NOT NULL,

    sequence_description TEXT,

    expected_length INTEGER,

    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    CONSTRAINT unique_source_sequence
        UNIQUE (source_id, sequence_name),

    CONSTRAINT valid_expected_length
        CHECK (
            expected_length IS NULL OR expected_length > 0
        )
);

CREATE INDEX idx_sequences_source
    ON sequence_lab.sequences(source_id);

-- ============================================================
-- 4. TEMPORAL OBSERVATIONS
-- ============================================================

CREATE TABLE sequence_lab.observations (
    observation_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    sequence_id BIGINT NOT NULL
        REFERENCES sequence_lab.sequences(sequence_id)
        ON DELETE CASCADE,

    event_timestamp TIMESTAMPTZ NOT NULL,

    event_position INTEGER NOT NULL,

    numerical_value DOUBLE PRECISION,

    categorical_value TEXT,

    payload JSONB NOT NULL DEFAULT '{}'::jsonb,

    ingested_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    CONSTRAINT valid_event_position
        CHECK (event_position >= 0),

    CONSTRAINT observation_has_value
        CHECK (
            numerical_value IS NOT NULL
            OR categorical_value IS NOT NULL
            OR payload <> '{}'::jsonb
        ),

    CONSTRAINT unique_sequence_position
        UNIQUE (sequence_id, event_position),

    CONSTRAINT unique_sequence_timestamp
        UNIQUE (sequence_id, event_timestamp)
);

CREATE INDEX idx_observations_sequence_time
    ON sequence_lab.observations(
        sequence_id,
        event_timestamp
    );

CREATE INDEX idx_observations_timestamp
    ON sequence_lab.observations(event_timestamp);

CREATE INDEX idx_observations_payload
    ON sequence_lab.observations
    USING GIN(payload);

-- ============================================================
-- 5. TEMPORAL INTEGRITY TRIGGER
--
-- Event positions and timestamps must increase together.
-- This prevents a position from contradicting event time.
-- ============================================================

CREATE OR REPLACE FUNCTION
sequence_lab.validate_observation_order()
RETURNS TRIGGER
LANGUAGE plpgsql
AS $$
DECLARE
    previous_position INTEGER;
    previous_timestamp TIMESTAMPTZ;
    next_position INTEGER;
    next_timestamp TIMESTAMPTZ;
BEGIN
    -- Serialize modifications to a particular sequence.
    PERFORM 1
    FROM sequence_lab.sequences
    WHERE sequence_id = NEW.sequence_id
    FOR UPDATE;

    IF NOT FOUND THEN
        RAISE EXCEPTION 'Unknown sequence %', NEW.sequence_id;
    END IF;

    SELECT event_position, event_timestamp
    INTO previous_position, previous_timestamp
    FROM sequence_lab.observations
    WHERE sequence_id = NEW.sequence_id
      AND event_position < NEW.event_position
    ORDER BY event_position DESC
    LIMIT 1;

    SELECT event_position, event_timestamp
    INTO next_position, next_timestamp
    FROM sequence_lab.observations
    WHERE sequence_id = NEW.sequence_id
      AND event_position > NEW.event_position
    ORDER BY event_position
    LIMIT 1;

    IF previous_timestamp IS NOT NULL
       AND previous_timestamp >= NEW.event_timestamp THEN
        RAISE EXCEPTION
            'Timestamp must follow previous event.';
    END IF;

    IF next_timestamp IS NOT NULL
       AND NEW.event_timestamp >= next_timestamp THEN
        RAISE EXCEPTION
            'Timestamp must precede next event.';
    END IF;

    RETURN NEW;
END;
$$;

CREATE TRIGGER trg_validate_observation_order
BEFORE INSERT OR UPDATE OF
    sequence_id,
    event_position,
    event_timestamp
ON sequence_lab.observations
FOR EACH ROW
EXECUTE FUNCTION
sequence_lab.validate_observation_order();

-- ============================================================
-- 6. DATASET PARTITIONS
-- ============================================================

CREATE TABLE sequence_lab.dataset_partitions (
    partition_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    sequence_id BIGINT NOT NULL
        REFERENCES sequence_lab.sequences(sequence_id)
        ON DELETE CASCADE,

    partition_type sequence_lab.dataset_partition NOT NULL,

    start_position INTEGER NOT NULL,

    end_position INTEGER NOT NULL,

    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    CONSTRAINT valid_partition_range
        CHECK (
            start_position >= 0
            AND end_position > start_position
        ),

    CONSTRAINT unique_sequence_partition
        UNIQUE (
            sequence_id,
            partition_type
        )
);

CREATE INDEX idx_dataset_partitions_sequence
    ON sequence_lab.dataset_partitions(
        sequence_id,
        partition_type
    );

-- ============================================================
-- 7. SLIDING WINDOWS
-- ============================================================

CREATE TABLE sequence_lab.sequence_windows (
    window_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    sequence_id BIGINT NOT NULL
        REFERENCES sequence_lab.sequences(sequence_id)
        ON DELETE CASCADE,

    partition_id BIGINT NOT NULL
        REFERENCES sequence_lab.dataset_partitions(partition_id),

    window_start INTEGER NOT NULL,

    window_size INTEGER NOT NULL,

    forecast_horizon INTEGER NOT NULL,

    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    CONSTRAINT valid_window_configuration
        CHECK (
            window_start >= 0
            AND window_size > 0
            AND forecast_horizon > 0
        ),

    CONSTRAINT unique_window_definition
        UNIQUE (
            sequence_id,
            window_start,
            window_size,
            forecast_horizon
        )
);

CREATE INDEX idx_sequence_windows_partition
    ON sequence_lab.sequence_windows(partition_id);

-- ============================================================
-- 8. TOKEN VOCABULARY
-- ============================================================

CREATE TABLE sequence_lab.vocabulary (
    token_id INTEGER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    token VARCHAR(250) NOT NULL UNIQUE,

    token_category VARCHAR(30) NOT NULL DEFAULT 'NORMAL',

    CONSTRAINT valid_token_category
        CHECK (
            token_category IN (
                'PAD',
                'START',
                'END',
                'UNKNOWN',
                'NORMAL'
            )
        )
);

-- ============================================================
-- 9. TEXT SEQUENCE TOKENS
-- ============================================================

CREATE TABLE sequence_lab.sequence_tokens (
    sequence_token_id BIGINT
        GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    sequence_id BIGINT NOT NULL
        REFERENCES sequence_lab.sequences(sequence_id)
        ON DELETE CASCADE,

    observation_id BIGINT
        REFERENCES sequence_lab.observations(observation_id)
        ON DELETE CASCADE,

    position INTEGER NOT NULL,

    token_id INTEGER NOT NULL
        REFERENCES sequence_lab.vocabulary(token_id),

    CONSTRAINT valid_token_position
        CHECK (position >= 0),

    CONSTRAINT unique_sequence_token_position
        UNIQUE (sequence_id, position)
);

CREATE INDEX idx_sequence_tokens_lookup
    ON sequence_lab.sequence_tokens(
        sequence_id,
        position
    );

-- ============================================================
-- 10. MODEL REGISTRY
-- ============================================================

CREATE TABLE sequence_lab.models (
    model_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    model_name VARCHAR(150) NOT NULL,

    model_version VARCHAR(40) NOT NULL,

    architecture VARCHAR(40) NOT NULL,

    embedding_dimension INTEGER NOT NULL,

    hidden_dimension INTEGER NOT NULL,

    vocabulary_size INTEGER NOT NULL,

    status sequence_lab.model_status NOT NULL DEFAULT 'CREATED',

    configuration JSONB NOT NULL DEFAULT '{}'::jsonb,

    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    CONSTRAINT unique_model_version
        UNIQUE (model_name, model_version),

    CONSTRAINT valid_model_dimensions
        CHECK (
            embedding_dimension > 0
            AND hidden_dimension > 0
            AND vocabulary_size >= 4
        ),

    CONSTRAINT valid_architecture
        CHECK (
            architecture IN (
                'RNN',
                'LSTM',
                'GRU',
                'TRANSFORMER'
            )
        )
);

CREATE INDEX idx_models_status
    ON sequence_lab.models(status);

-- ============================================================
-- 11. TRAINING RUNS
-- ============================================================

CREATE TABLE sequence_lab.training_runs (
    training_run_id BIGINT
        GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    model_id BIGINT NOT NULL
        REFERENCES sequence_lab.models(model_id),

    training_partition_id BIGINT NOT NULL
        REFERENCES sequence_lab.dataset_partitions(partition_id),

    validation_partition_id BIGINT
        REFERENCES sequence_lab.dataset_partitions(partition_id),

    epoch_count INTEGER NOT NULL,

    learning_rate NUMERIC(12, 8) NOT NULL,

    training_loss NUMERIC(14, 8),

    validation_loss NUMERIC(14, 8),

    started_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    completed_at TIMESTAMPTZ,

    CONSTRAINT valid_epoch_count
        CHECK (epoch_count > 0),

    CONSTRAINT valid_learning_rate
        CHECK (learning_rate > 0),

    CONSTRAINT valid_training_losses
        CHECK (
            (training_loss IS NULL OR training_loss >= 0)
            AND
            (validation_loss IS NULL OR validation_loss >= 0)
        ),

    CONSTRAINT valid_training_period
        CHECK (
            completed_at IS NULL
            OR completed_at >= started_at
        )
);

CREATE INDEX idx_training_runs_model
    ON sequence_lab.training_runs(
        model_id,
        started_at DESC
    );

-- ============================================================
-- 12. SEQUENCE PREDICTIONS
-- ============================================================

CREATE TABLE sequence_lab.predictions (
    prediction_id BIGINT
        GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    model_id BIGINT NOT NULL
        REFERENCES sequence_lab.models(model_id),

    window_id BIGINT NOT NULL
        REFERENCES sequence_lab.sequence_windows(window_id),

    prediction_status sequence_lab.prediction_status
        NOT NULL DEFAULT 'GENERATED',

    predicted_values DOUBLE PRECISION[] NOT NULL,

    actual_values DOUBLE PRECISION[],

    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    CONSTRAINT nonempty_predictions
        CHECK (cardinality(predicted_values) > 0),

    CONSTRAINT valid_actual_values
        CHECK (
            actual_values IS NULL
            OR cardinality(actual_values) > 0
        )
);

CREATE INDEX idx_predictions_model_date
    ON sequence_lab.predictions(
        model_id,
        created_at DESC
    );

-- ============================================================
-- 13. EVALUATION RESULTS
-- ============================================================

CREATE TABLE sequence_lab.evaluation_results (
    evaluation_id BIGINT
        GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    prediction_id BIGINT NOT NULL UNIQUE
        REFERENCES sequence_lab.predictions(prediction_id),

    mean_absolute_error NUMERIC(14, 8) NOT NULL,

    mean_squared_error NUMERIC(14, 8) NOT NULL,

    evaluated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    CONSTRAINT nonnegative_evaluation_metrics
        CHECK (
            mean_absolute_error >= 0
            AND mean_squared_error >= 0
        )
);

-- ============================================================
-- 14. MODEL STATE TRANSITION VALIDATION
-- ============================================================

CREATE OR REPLACE FUNCTION
sequence_lab.validate_model_transition()
RETURNS TRIGGER
LANGUAGE plpgsql
AS $$
BEGIN
    IF OLD.status = 'RETIRED' THEN
        RAISE EXCEPTION
            'Retired models cannot change state.';
    END IF;

    IF OLD.status = 'FAILED'
       AND NEW.status NOT IN ('CREATED', 'RETIRED') THEN
        RAISE EXCEPTION
            'Failed model requires an explicit recovery process.';
    END IF;

    IF OLD.status = 'DEPLOYED'
       AND NEW.status NOT IN ('DEPLOYED', 'RETIRED') THEN
        RAISE EXCEPTION
            'Deployed model must be retired before retraining.';
    END IF;

    IF OLD.status = 'CREATED'
       AND NEW.status NOT IN ('CREATED', 'TRAINING', 'FAILED') THEN
        RAISE EXCEPTION
            'Invalid CREATED transition.';
    END IF;

    IF OLD.status = 'TRAINING'
       AND NEW.status NOT IN ('TRAINING', 'TRAINED', 'FAILED') THEN
        RAISE EXCEPTION
            'Invalid TRAINING transition.';
    END IF;

    IF OLD.status = 'TRAINED'
       AND NEW.status NOT IN ('TRAINED', 'VALIDATED', 'FAILED') THEN
        RAISE EXCEPTION
            'Invalid TRAINED transition.';
    END IF;

    IF OLD.status = 'VALIDATED'
       AND NEW.status NOT IN ('VALIDATED', 'DEPLOYED', 'FAILED') THEN
        RAISE EXCEPTION
            'Invalid VALIDATED transition.';
    END IF;

    RETURN NEW;
END;
$$;

CREATE TRIGGER trg_model_transition
BEFORE UPDATE OF status
ON sequence_lab.models
FOR EACH ROW
EXECUTE FUNCTION
sequence_lab.validate_model_transition();

-- ============================================================
-- 15. WINDOW GENERATION PROCEDURE
--
-- Only complete windows contained within a partition are created.
-- The source and target positions remain distinct.
-- ============================================================

CREATE OR REPLACE PROCEDURE
sequence_lab.generate_windows(
    p_sequence_id BIGINT,
    p_partition_id BIGINT,
    p_window_size INTEGER,
    p_horizon INTEGER
)
LANGUAGE plpgsql
AS $$
DECLARE
    partition_record RECORD;
    position_value INTEGER;
    final_start INTEGER;
BEGIN
    IF p_window_size <= 0 OR p_horizon <= 0 THEN
        RAISE EXCEPTION
            'Window size and horizon must be positive.';
    END IF;

    SELECT *
    INTO partition_record
    FROM sequence_lab.dataset_partitions
    WHERE partition_id = p_partition_id
      AND sequence_id = p_sequence_id;

    IF NOT FOUND THEN
        RAISE EXCEPTION
            'Partition does not belong to requested sequence.';
    END IF;

    final_start :=
        partition_record.end_position
        - p_window_size
        - p_horizon;

    IF final_start < partition_record.start_position THEN
        RAISE EXCEPTION
            'Insufficient observations for a complete window.';
    END IF;

    FOR position_value IN
        partition_record.start_position..final_start
    LOOP
        INSERT INTO sequence_lab.sequence_windows (
            sequence_id,
            partition_id,
            window_start,
            window_size,
            forecast_horizon
        )
        SELECT
            p_sequence_id,
            p_partition_id,
            position_value,
            p_window_size,
            p_horizon
        WHERE (
            SELECT COUNT(*)
            FROM sequence_lab.observations
            WHERE sequence_id = p_sequence_id
              AND event_position BETWEEN
                  position_value
                  AND position_value
                      + p_window_size
                      + p_horizon - 1
        ) = p_window_size + p_horizon
        ON CONFLICT DO NOTHING;
    END LOOP;
END;
$$;

-- ============================================================
-- 16. WINDOW RETRIEVAL FUNCTION
-- ============================================================

CREATE OR REPLACE FUNCTION
sequence_lab.get_window_values(
    p_window_id BIGINT
)
RETURNS TABLE (
    position INTEGER,
    numerical_value DOUBLE PRECISION,
    sequence_role TEXT
)
LANGUAGE sql
STABLE
AS $$
    SELECT
        o.event_position,
        o.numerical_value,
        CASE
            WHEN o.event_position <
                w.window_start + w.window_size
            THEN 'INPUT'
            ELSE 'TARGET'
        END
    FROM sequence_lab.sequence_windows w
    JOIN sequence_lab.observations o
      ON o.sequence_id = w.sequence_id
     AND o.event_position >= w.window_start
     AND o.event_position <
         w.window_start + w.window_size + w.forecast_horizon
    WHERE w.window_id = p_window_id
    ORDER BY o.event_position;
$$;

-- ============================================================
-- 17. EVALUATION FUNCTION
-- ============================================================

CREATE OR REPLACE FUNCTION
sequence_lab.calculate_mae(
    actual_values DOUBLE PRECISION[],
    predicted_values DOUBLE PRECISION[]
)
RETURNS DOUBLE PRECISION
LANGUAGE plpgsql
IMMUTABLE
AS $$
DECLARE
    index_value INTEGER;
    total_error DOUBLE PRECISION := 0;
BEGIN
    IF actual_values IS NULL
       OR predicted_values IS NULL
       OR cardinality(actual_values) = 0
       OR cardinality(actual_values)
          <> cardinality(predicted_values) THEN
        RAISE EXCEPTION
            'Actual and predicted arrays must have equal nonzero length.';
    END IF;

    FOR index_value IN
        1..cardinality(actual_values)
    LOOP
        IF actual_values[index_value] IS NULL
           OR predicted_values[index_value] IS NULL
           OR NOT isfinite(actual_values[index_value])
           OR NOT isfinite(predicted_values[index_value]) THEN
            RAISE EXCEPTION
                'Evaluation values must be finite and non-null.';
        END IF;

        total_error := total_error + ABS(
            actual_values[index_value]
            - predicted_values[index_value]
        );
    END LOOP;

    RETURN total_error / cardinality(actual_values);
END;
$$;

-- ============================================================
-- 18. EVALUATION PROCEDURE
-- ============================================================

CREATE OR REPLACE PROCEDURE
sequence_lab.evaluate_prediction(
    p_prediction_id BIGINT
)
LANGUAGE plpgsql
AS $$
DECLARE
    prediction_record RECORD;
    mae_value DOUBLE PRECISION;
    mse_value DOUBLE PRECISION;
    index_value INTEGER;
BEGIN
    SELECT *
    INTO prediction_record
    FROM sequence_lab.predictions
    WHERE prediction_id = p_prediction_id
    FOR UPDATE;

    IF NOT FOUND THEN
        RAISE EXCEPTION 'Prediction does not exist.';
    END IF;

    IF prediction_record.actual_values IS NULL THEN
        RAISE EXCEPTION
            'Actual values are required for evaluation.';
    END IF;

    IF cardinality(prediction_record.actual_values)
       <> cardinality(prediction_record.predicted_values) THEN
        RAISE EXCEPTION
            'Actual and predicted horizons differ.';
    END IF;

    mae_value := sequence_lab.calculate_mae(
        prediction_record.actual_values,
        prediction_record.predicted_values
    );

    mse_value := 0;

    FOR index_value IN
        1..cardinality(prediction_record.actual_values)
    LOOP
        mse_value := mse_value + POWER(
            prediction_record.actual_values[index_value]
            - prediction_record.predicted_values[index_value],
            2
        );
    END LOOP;

    mse_value :=
        mse_value /
        cardinality(prediction_record.actual_values);

    INSERT INTO sequence_lab.evaluation_results (
        prediction_id,
        mean_absolute_error,
        mean_squared_error
    )
    VALUES (
        p_prediction_id,
        mae_value,
        mse_value
    );

    UPDATE sequence_lab.predictions
    SET prediction_status = 'EVALUATED'
    WHERE prediction_id = p_prediction_id;
END;
$$;

-- ============================================================
-- 19. REPORTING VIEW
-- ============================================================

CREATE OR REPLACE VIEW
sequence_lab.sequence_summary AS
SELECT
    s.sequence_id,
    s.sequence_name,
    src.source_name,
    COUNT(o.observation_id) AS observation_count,
    MIN(o.event_timestamp) AS first_event,
    MAX(o.event_timestamp) AS last_event,
    AVG(o.numerical_value) AS mean_value,
    STDDEV_POP(o.numerical_value) AS standard_deviation,
    MIN(o.numerical_value) AS minimum_value,
    MAX(o.numerical_value) AS maximum_value
FROM sequence_lab.sequences s
JOIN sequence_lab.sequence_sources src
    ON src.source_id = s.source_id
LEFT JOIN sequence_lab.observations o
    ON o.sequence_id = s.sequence_id
GROUP BY
    s.sequence_id,
    s.sequence_name,
    src.source_name;

-- ============================================================
-- 20. SAMPLE SOURCE DATA
-- ============================================================

INSERT INTO sequence_lab.sequence_sources (
    source_name,
    description,
    source_type
)
VALUES
(
    'Industrial Temperature Sensor',
    'Sequential temperature measurements.',
    'SENSOR'
),
(
    'Application Event Stream',
    'Ordered application activity events.',
    'LOG'
);

INSERT INTO sequence_lab.sequences (
    source_id,
    sequence_name,
    sequence_description,
    expected_length
)
VALUES
(
    1,
    'temperature_series_001',
    'Forty sequential temperature observations.',
    40
),
(
    2,
    'application_activity_001',
    'Application event sequence.',
    6
);

-- ============================================================
-- 21. SAMPLE NUMERICAL OBSERVATIONS
-- ============================================================

INSERT INTO sequence_lab.observations (
    sequence_id,
    event_timestamp,
    event_position,
    numerical_value,
    payload
)
SELECT
    1,
    TIMESTAMPTZ '2026-01-01 00:00:00+00'
        + make_interval(mins => position_value * 5),
    position_value,
    100 + position_value * 2.5
        + SIN(position_value::DOUBLE PRECISION / 3) * 4,
    jsonb_build_object(
        'sensor_id', 'TEMP-001',
        'unit', 'celsius',
        'quality', 'valid'
    )
FROM generate_series(0, 39) AS position_value;

-- ============================================================
-- 22. SAMPLE TEXT EVENT SEQUENCE
-- ============================================================

INSERT INTO sequence_lab.observations (
    sequence_id,
    event_timestamp,
    event_position,
    categorical_value,
    payload
)
VALUES
(
    2,
    '2026-01-02 09:00:00+00',
    0,
    'USER_LOGIN',
    '{"actor":"user_101"}'
),
(
    2,
    '2026-01-02 09:01:00+00',
    1,
    'PAGE_OPEN',
    '{"page":"/dashboard"}'
),
(
    2,
    '2026-01-02 09:02:00+00',
    2,
    'SEARCH',
    '{"query_category":"analytics"}'
),
(
    2,
    '2026-01-02 09:03:00+00',
    3,
    'REPORT_REQUEST',
    '{"report_id":"R-100"}'
),
(
    2,
    '2026-01-02 09:04:00+00',
    4,
    'REPORT_GENERATED',
    '{"report_id":"R-100"}'
),
(
    2,
    '2026-01-02 09:05:00+00',
    5,
    'USER_LOGOUT',
    '{"actor":"user_101"}'
);

-- ============================================================
-- 23. DATASET PARTITION CONFIGURATION
--
-- Positions use half-open intervals:
-- [start_position, end_position)
-- ============================================================

INSERT INTO sequence_lab.dataset_partitions (
    sequence_id,
    partition_type,
    start_position,
    end_position
)
VALUES
(1, 'TRAINING', 0, 28),
(1, 'VALIDATION', 28, 34),
(1, 'TESTING', 34, 40);

-- ============================================================
-- 24. GENERATE SLIDING WINDOWS
-- ============================================================

CALL sequence_lab.generate_windows(
    1,
    1,
    5,
    2
);

CALL sequence_lab.generate_windows(
    1,
    2,
    5,
    2
);

CALL sequence_lab.generate_windows(
    1,
    3,
    5,
    2
);

-- ============================================================
-- 25. VOCABULARY SAMPLE DATA
-- ============================================================

INSERT INTO sequence_lab.vocabulary (
    token,
    token_category
)
VALUES
('<PAD>', 'PAD'),
('<SOS>', 'START'),
('<EOS>', 'END'),
('<UNK>', 'UNKNOWN'),
('USER_LOGIN', 'NORMAL'),
('PAGE_OPEN', 'NORMAL'),
('SEARCH', 'NORMAL'),
('REPORT_REQUEST', 'NORMAL'),
('REPORT_GENERATED', 'NORMAL'),
('USER_LOGOUT', 'NORMAL');

INSERT INTO sequence_lab.sequence_tokens (
    sequence_id,
    observation_id,
    position,
    token_id
)
SELECT
    o.sequence_id,
    o.observation_id,
    o.event_position,
    v.token_id
FROM sequence_lab.observations o
JOIN sequence_lab.vocabulary v
    ON v.token = o.categorical_value
WHERE o.sequence_id = 2;

-- ============================================================
-- 26. MODEL REGISTRATION
-- ============================================================

INSERT INTO sequence_lab.models (
    model_name,
    model_version,
    architecture,
    embedding_dimension,
    hidden_dimension,
    vocabulary_size,
    status,
    configuration
)
VALUES
(
    'Industrial Sequence Predictor',
    '1.0.0',
    'GRU',
    16,
    32,
    100,
    'CREATED',
    '{
        "window_size": 5,
        "forecast_horizon": 2,
        "optimizer": "Adam",
        "loss": "MAE"
    }'::jsonb
),
(
    'Application Event Translator',
    '1.0.0',
    'LSTM',
    24,
    48,
    10,
    'CREATED',
    '{
        "encoder": "LSTM",
        "decoder": "LSTM",
        "teacher_forcing": true
    }'::jsonb
);

-- ============================================================
-- 27. TRAINING RUN
-- ============================================================

UPDATE sequence_lab.models
SET status = 'TRAINING'
WHERE model_id = 1;

INSERT INTO sequence_lab.training_runs (
    model_id,
    training_partition_id,
    validation_partition_id,
    epoch_count,
    learning_rate,
    training_loss,
    validation_loss,
    started_at,
    completed_at
)
VALUES
(
    1,
    1,
    2,
    50,
    0.001,
    0.125,
    0.148,
    NOW() - INTERVAL '2 hours',
    NOW() - INTERVAL '1 hour'
);

UPDATE sequence_lab.models
SET status = 'TRAINED'
WHERE model_id = 1;

UPDATE sequence_lab.models
SET status = 'VALIDATED'
WHERE model_id = 1;

UPDATE sequence_lab.models
SET status = 'DEPLOYED'
WHERE model_id = 1;

-- ============================================================
-- 28. SAMPLE PREDICTIONS
-- ============================================================

INSERT INTO sequence_lab.predictions (
    model_id,
    window_id,
    predicted_values,
    actual_values
)
SELECT
    1,
    w.window_id,
    ARRAY[
        160.5::DOUBLE PRECISION,
        163.0::DOUBLE PRECISION
    ],
    ARRAY[
        161.2::DOUBLE PRECISION,
        164.1::DOUBLE PRECISION
    ]
FROM sequence_lab.sequence_windows w
WHERE w.sequence_id = 1
  AND w.partition_id = 3
ORDER BY w.window_start
LIMIT 1;

-- ============================================================
-- 29. EVALUATE PREDICTION
-- ============================================================

CALL sequence_lab.evaluate_prediction(1);

COMMIT;

-- ============================================================
-- 30. RETRIEVAL QUERIES
-- ============================================================

-- Retrieve observations in temporal order.

SELECT
    sequence_id,
    event_position,
    event_timestamp,
    numerical_value
FROM sequence_lab.observations
WHERE sequence_id = 1
ORDER BY event_timestamp;

-- Retrieve a sequence summary.

SELECT *
FROM sequence_lab.sequence_summary
ORDER BY sequence_id;

-- Retrieve a particular sliding window.

SELECT *
FROM sequence_lab.get_window_values(1);

-- ============================================================
-- 31. VALIDATION QUERIES
-- ============================================================

-- Detect missing positions.

WITH ordered_events AS (
    SELECT
        sequence_id,
        event_position,
        LAG(event_position) OVER (
            PARTITION BY sequence_id
            ORDER BY event_position
        ) AS previous_position
    FROM sequence_lab.observations
)
SELECT
    sequence_id,
    previous_position,
    event_position,
    event_position - previous_position AS position_gap
FROM ordered_events
WHERE previous_position IS NOT NULL
  AND event_position - previous_position > 1;

-- Detect sequences whose actual length differs from expectation.

SELECT
    s.sequence_id,
    s.sequence_name,
    s.expected_length,
    COUNT(o.observation_id) AS actual_length
FROM sequence_lab.sequences s
LEFT JOIN sequence_lab.observations o
    ON o.sequence_id = s.sequence_id
GROUP BY
    s.sequence_id,
    s.sequence_name,
    s.expected_length
HAVING s.expected_length IS NOT NULL
   AND COUNT(o.observation_id) <> s.expected_length;

-- Detect incomplete numerical observations.

SELECT
    observation_id,
    sequence_id,
    event_position
FROM sequence_lab.observations
WHERE sequence_id = 1
  AND numerical_value IS NULL;

-- ============================================================
-- 32. AGGREGATION QUERIES
-- ============================================================

SELECT
    sequence_id,
    COUNT(*) AS observation_count,
    AVG(numerical_value) AS average_value,
    MIN(numerical_value) AS minimum_value,
    MAX(numerical_value) AS maximum_value,
    STDDEV_POP(numerical_value) AS population_stddev
FROM sequence_lab.observations
WHERE numerical_value IS NOT NULL
GROUP BY sequence_id;

-- Calculate changes between consecutive observations.

SELECT
    sequence_id,
    event_position,
    numerical_value,
    numerical_value - LAG(numerical_value) OVER (
        PARTITION BY sequence_id
        ORDER BY event_position
    ) AS temporal_difference
FROM sequence_lab.observations
WHERE numerical_value IS NOT NULL
ORDER BY sequence_id, event_position;

-- ============================================================
-- 33. SEQUENCE-TO-SEQUENCE TRAINING DATA
-- ============================================================

-- Each output row represents one decoder training position.
-- The preceding target token is used as the decoder input.

WITH ordered_tokens AS (
    SELECT
        sequence_id,
        position,
        token_id,
        LAG(token_id) OVER (
            PARTITION BY sequence_id
            ORDER BY position
        ) AS previous_token
    FROM sequence_lab.sequence_tokens
)
SELECT
    sequence_id,
    position,
    COALESCE(previous_token, 2) AS decoder_input_token,
    token_id AS expected_output_token
FROM ordered_tokens
ORDER BY sequence_id, position;

-- ============================================================
-- 34. ELIGIBILITY DETERMINATION
-- ============================================================

-- A model is eligible for deployment only when:
-- 1. It has reached VALIDATED state.
-- 2. A completed training run exists.
-- 3. Training and validation losses are recorded.
-- 4. Validation loss does not exceed the configured threshold.

SELECT
    m.model_id,
    m.model_name,
    m.model_version,
    m.status,
    tr.training_loss,
    tr.validation_loss,
    CASE
        WHEN m.status <> 'VALIDATED'
            THEN 'NOT_ELIGIBLE_MODEL_STATE'
        WHEN tr.training_run_id IS NULL
            THEN 'NO_COMPLETED_TRAINING'
        WHEN tr.training_loss IS NULL
            THEN 'MISSING_TRAINING_METRIC'
        WHEN tr.validation_loss IS NULL
            THEN 'MISSING_VALIDATION_METRIC'
        WHEN tr.validation_loss > 0.20
            THEN 'VALIDATION_THRESHOLD_FAILED'
        ELSE 'ELIGIBLE'
    END AS deployment_eligibility
FROM sequence_lab.models m
LEFT JOIN LATERAL (
    SELECT *
    FROM sequence_lab.training_runs t
    WHERE t.model_id = m.model_id
      AND t.completed_at IS NOT NULL
    ORDER BY t.completed_at DESC
    LIMIT 1
) tr ON TRUE
ORDER BY m.model_id;

-- ============================================================
-- 35. MODEL PERFORMANCE REPORT
-- ============================================================

SELECT
    m.model_name,
    m.model_version,
    COUNT(e.evaluation_id) AS evaluated_predictions,
    AVG(e.mean_absolute_error) AS average_mae,
    AVG(e.mean_squared_error) AS average_mse,
    MIN(e.mean_absolute_error) AS best_mae,
    MAX(e.mean_absolute_error) AS worst_mae
FROM sequence_lab.models m
LEFT JOIN sequence_lab.predictions p
    ON p.model_id = m.model_id
LEFT JOIN sequence_lab.evaluation_results e
    ON e.prediction_id = p.prediction_id
GROUP BY
    m.model_id,
    m.model_name,
    m.model_version
ORDER BY average_mae NULLS LAST;

-- ============================================================
-- 36. WORKFLOW STATE REPORT
-- ============================================================

SELECT
    status,
    COUNT(*) AS model_count
FROM sequence_lab.models
GROUP BY status
ORDER BY status;

-- ============================================================
-- 37. FAILURE-HANDLING DEMONSTRATIONS
-- ============================================================

-- Uncomment individually to test constraint failures.

-- Duplicate sequence position:
-- INSERT INTO sequence_lab.observations (
--     sequence_id,
--     event_timestamp,
--     event_position,
--     numerical_value
-- )
-- VALUES (
--     1,
--     NOW(),
--     0,
--     120.0
-- );

-- Invalid window:
-- CALL sequence_lab.generate_windows(1, 1, 100, 10);

-- Invalid evaluation dimensions:
-- SELECT sequence_lab.calculate_mae(
--     ARRAY[1.0, 2.0],
--     ARRAY[1.0]
-- );

-- Invalid state transition:
-- UPDATE sequence_lab.models
-- SET status = 'TRAINING'
-- WHERE model_id = 1;

-- ============================================================
-- 38. QUERY PERFORMANCE INSPECTION
-- ============================================================

EXPLAIN
SELECT
    event_position,
    numerical_value
FROM sequence_lab.observations
WHERE sequence_id = 1
ORDER BY event_position;

-- ============================================================
-- END OF SEQUENCE MODELING DATABASE SCRIPT
-- ============================================================
