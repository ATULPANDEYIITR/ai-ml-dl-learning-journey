/*
============================================================
RECURRENT NEURAL NETWORK DATABASE MANAGEMENT SYSTEM
PostgreSQL 14+

Models:
- RNN architectures
- Model versions and parameters
- Sequence datasets
- Input timesteps
- Hidden-state observations
- Inference sessions
- Sequence predictions
- Model evaluation
- Training runs
- Operational event records

The database stores model metadata and numerical state snapshots.
Numerical matrix computation and gradient optimization are
performed by the application layer.
============================================================
*/

BEGIN;

CREATE SCHEMA IF NOT EXISTS rnn_platform;

SET search_path TO rnn_platform, public;

-- ==========================================================
-- 1. Domain types
-- ==========================================================

CREATE TYPE architecture_type AS ENUM (
    'VANILLA_RNN',
    'LSTM',
    'GRU',
    'BIDIRECTIONAL_RNN'
);

CREATE TYPE model_status AS ENUM (
    'DRAFT',
    'TRAINING',
    'VALIDATING',
    'DEPLOYED',
    'RETIRED',
    'FAILED'
);

CREATE TYPE sequence_status AS ENUM (
    'CREATED',
    'READY',
    'PROCESSING',
    'COMPLETED',
    'FAILED'
);

CREATE TYPE session_status AS ENUM (
    'ACTIVE',
    'RESET',
    'CLOSED',
    'FAILED'
);

CREATE TYPE prediction_status AS ENUM (
    'PENDING',
    'COMPLETED',
    'FAILED'
);

CREATE TYPE training_status AS ENUM (
    'QUEUED',
    'RUNNING',
    'COMPLETED',
    'FAILED',
    'CANCELLED'
);

-- ==========================================================
-- 2. Models
-- ==========================================================

CREATE TABLE rnn_models (
    model_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    model_name VARCHAR(150) NOT NULL,

    architecture architecture_type NOT NULL,

    input_size INTEGER NOT NULL CHECK (input_size > 0),

    hidden_size INTEGER NOT NULL CHECK (hidden_size > 0),

    output_size INTEGER NOT NULL CHECK (output_size > 0),

    maximum_sequence_length INTEGER NOT NULL
        CHECK (maximum_sequence_length > 0),

    learning_rate NUMERIC(12, 8)
        CHECK (learning_rate > 0),

    gradient_clip NUMERIC(12, 6)
        CHECK (gradient_clip > 0),

    status model_status NOT NULL DEFAULT 'DRAFT',

    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,

    updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,

    UNIQUE (model_name)
);

CREATE TABLE model_versions (
    version_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    model_id BIGINT NOT NULL
        REFERENCES rnn_models(model_id),

    version_number INTEGER NOT NULL CHECK (version_number > 0),

    parameter_format VARCHAR(30) NOT NULL DEFAULT 'MATRIX_V1',

    parameter_checksum VARCHAR(128),

    parameter_metadata JSONB NOT NULL DEFAULT '{}'::jsonb,

    training_dataset_description TEXT,

    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,

    UNIQUE (model_id, version_number),

    CHECK (jsonb_typeof(parameter_metadata) = 'object')
);

-- ==========================================================
-- 3. Model parameters
-- ==========================================================

CREATE TABLE model_parameters (
    parameter_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    version_id BIGINT NOT NULL
        REFERENCES model_versions(version_id) ON DELETE CASCADE,

    parameter_name VARCHAR(30) NOT NULL
        CHECK (parameter_name IN ('Wxh', 'Whh', 'Why', 'bh', 'by')),

    tensor_shape INTEGER[] NOT NULL,

    parameter_values JSONB NOT NULL,

    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,

    UNIQUE (version_id, parameter_name),

    CHECK (array_length(tensor_shape, 1) IS NOT NULL),

    CHECK (
        jsonb_typeof(parameter_values) IN ('array', 'object')
    )
);

-- ==========================================================
-- 4. Sequence datasets
-- ==========================================================

CREATE TABLE sequence_datasets (
    dataset_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    dataset_name VARCHAR(150) NOT NULL UNIQUE,

    description TEXT,

    input_size INTEGER NOT NULL CHECK (input_size > 0),

    output_size INTEGER NOT NULL CHECK (output_size > 0),

    source_name VARCHAR(150),

    is_active BOOLEAN NOT NULL DEFAULT TRUE,

    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE sequences (
    sequence_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    dataset_id BIGINT NOT NULL
        REFERENCES sequence_datasets(dataset_id),

    external_reference VARCHAR(150),

    sequence_label JSONB,

    expected_length INTEGER
        CHECK (expected_length IS NULL OR expected_length > 0),

    status sequence_status NOT NULL DEFAULT 'CREATED',

    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,

    UNIQUE (dataset_id, external_reference),

    CHECK (
        sequence_label IS NULL
        OR jsonb_typeof(sequence_label) IN ('array', 'object', 'number', 'string')
    )
);

CREATE TABLE sequence_steps (
    step_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    sequence_id BIGINT NOT NULL
        REFERENCES sequences(sequence_id) ON DELETE CASCADE,

    timestep INTEGER NOT NULL CHECK (timestep >= 0),

    input_vector JSONB NOT NULL,

    recorded_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,

    UNIQUE (sequence_id, timestep),

    CHECK (jsonb_typeof(input_vector) = 'array')
);

-- ==========================================================
-- 5. Inference sessions
-- ==========================================================

CREATE TABLE inference_sessions (
    session_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    session_reference UUID NOT NULL UNIQUE,

    version_id BIGINT NOT NULL
        REFERENCES model_versions(version_id),

    session_name VARCHAR(150) NOT NULL,

    status session_status NOT NULL DEFAULT 'ACTIVE',

    current_timestep INTEGER NOT NULL DEFAULT 0
        CHECK (current_timestep >= 0),

    maximum_sequence_length INTEGER NOT NULL
        CHECK (maximum_sequence_length > 0),

    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,

    last_activity_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,

    closed_at TIMESTAMPTZ,

    CHECK (
        (status = 'CLOSED' AND closed_at IS NOT NULL)
        OR
        (status <> 'CLOSED' AND closed_at IS NULL)
    ),

    CHECK (current_timestep <= maximum_sequence_length)
);

-- ==========================================================
-- 6. Hidden states
-- ==========================================================

CREATE TABLE hidden_state_snapshots (
    snapshot_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    session_id BIGINT NOT NULL
        REFERENCES inference_sessions(session_id) ON DELETE CASCADE,

    timestep INTEGER NOT NULL CHECK (timestep >= 0),

    hidden_vector JSONB NOT NULL,

    state_norm NUMERIC(20, 10),

    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,

    UNIQUE (session_id, timestep),

    CHECK (jsonb_typeof(hidden_vector) = 'array'),

    CHECK (state_norm IS NULL OR state_norm >= 0)
);

-- ==========================================================
-- 7. Predictions
-- ==========================================================

CREATE TABLE sequence_predictions (
    prediction_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    sequence_id BIGINT NOT NULL
        REFERENCES sequences(sequence_id),

    version_id BIGINT NOT NULL
        REFERENCES model_versions(version_id),

    session_id BIGINT
        REFERENCES inference_sessions(session_id),

    prediction JSONB,

    confidence NUMERIC(12, 10)
        CHECK (
            confidence IS NULL
            OR confidence BETWEEN 0 AND 1
        ),

    status prediction_status NOT NULL DEFAULT 'PENDING',

    error_message TEXT,

    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,

    completed_at TIMESTAMPTZ,

    CHECK (
        (status = 'COMPLETED' AND prediction IS NOT NULL)
        OR
        (status <> 'COMPLETED')
    )
);

-- ==========================================================
-- 8. Training records
-- ==========================================================

CREATE TABLE training_runs (
    training_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    version_id BIGINT NOT NULL
        REFERENCES model_versions(version_id),

    dataset_id BIGINT NOT NULL
        REFERENCES sequence_datasets(dataset_id),

    epoch_count INTEGER NOT NULL CHECK (epoch_count > 0),

    batch_size INTEGER NOT NULL CHECK (batch_size > 0),

    optimizer VARCHAR(40) NOT NULL,

    learning_rate NUMERIC(12, 8) NOT NULL
        CHECK (learning_rate > 0),

    training_status training_status NOT NULL DEFAULT 'QUEUED',

    training_loss NUMERIC(18, 10),

    validation_loss NUMERIC(18, 10),

    started_at TIMESTAMPTZ,

    completed_at TIMESTAMPTZ,

    failure_reason TEXT,

    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,

    CHECK (training_loss IS NULL OR training_loss >= 0),

    CHECK (validation_loss IS NULL OR validation_loss >= 0)
);

-- ==========================================================
-- 9. Evaluation metrics
-- ==========================================================

CREATE TABLE model_evaluations (
    evaluation_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    version_id BIGINT NOT NULL
        REFERENCES model_versions(version_id),

    dataset_id BIGINT NOT NULL
        REFERENCES sequence_datasets(dataset_id),

    accuracy NUMERIC(12, 10)
        CHECK (accuracy BETWEEN 0 AND 1),

    precision_score NUMERIC(12, 10)
        CHECK (precision_score BETWEEN 0 AND 1),

    recall_score NUMERIC(12, 10)
        CHECK (recall_score BETWEEN 0 AND 1),

    f1_score NUMERIC(12, 10)
        CHECK (f1_score BETWEEN 0 AND 1),

    mean_squared_error NUMERIC(18, 10)
        CHECK (mean_squared_error >= 0),

    evaluated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- ==========================================================
-- 10. Operational event log
-- ==========================================================

CREATE TABLE rnn_events (
    event_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    session_id BIGINT
        REFERENCES inference_sessions(session_id),

    event_type VARCHAR(60) NOT NULL,

    event_details JSONB NOT NULL DEFAULT '{}'::jsonb,

    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,

    CHECK (jsonb_typeof(event_details) = 'object')
);

-- ==========================================================
-- 11. Performance indexes
-- ==========================================================

CREATE INDEX idx_sequences_dataset_status
    ON sequences(dataset_id, status);

CREATE INDEX idx_sequence_steps_sequence_timestep
    ON sequence_steps(sequence_id, timestep);

CREATE INDEX idx_sessions_status_activity
    ON inference_sessions(status, last_activity_at);

CREATE INDEX idx_hidden_states_session_timestep
    ON hidden_state_snapshots(session_id, timestep DESC);

CREATE INDEX idx_predictions_version_status
    ON sequence_predictions(version_id, status);

CREATE INDEX idx_training_runs_status
    ON training_runs(training_status, created_at DESC);

CREATE INDEX idx_evaluations_version
    ON model_evaluations(version_id, evaluated_at DESC);

CREATE INDEX idx_events_created
    ON rnn_events(created_at DESC);

-- ==========================================================
-- 12. Automatic timestamp management
-- ==========================================================

CREATE FUNCTION update_modified_timestamp()
RETURNS TRIGGER
LANGUAGE plpgsql
AS $$
BEGIN
    NEW.updated_at = CURRENT_TIMESTAMP;
    RETURN NEW;
END;
$$;

CREATE TRIGGER trg_model_updated
BEFORE UPDATE ON rnn_models
FOR EACH ROW
EXECUTE FUNCTION update_modified_timestamp();

-- ==========================================================
-- 13. Input validation trigger
-- ==========================================================

CREATE FUNCTION validate_sequence_step()
RETURNS TRIGGER
LANGUAGE plpgsql
AS $$
DECLARE
    expected_size INTEGER;
    sequence_limit INTEGER;
    current_status sequence_status;
BEGIN
    SELECT
        d.input_size,
        s.expected_length,
        s.status
    INTO
        expected_size,
        sequence_limit,
        current_status
    FROM sequences s
    JOIN sequence_datasets d
        ON d.dataset_id = s.dataset_id
    WHERE s.sequence_id = NEW.sequence_id
    FOR UPDATE OF s;

    IF NOT FOUND THEN
        RAISE EXCEPTION 'Sequence does not exist';
    END IF;

    IF current_status IN ('COMPLETED', 'FAILED') THEN
        RAISE EXCEPTION 'Cannot modify a terminal sequence';
    END IF;

    IF jsonb_typeof(NEW.input_vector) <> 'array' THEN
        RAISE EXCEPTION 'Input must be a JSON array';
    END IF;

    IF jsonb_array_length(NEW.input_vector) <> expected_size THEN
        RAISE EXCEPTION
            'Input dimension mismatch: expected %, received %',
            expected_size,
            jsonb_array_length(NEW.input_vector);
    END IF;

    IF sequence_limit IS NOT NULL
       AND NEW.timestep >= sequence_limit THEN
        RAISE EXCEPTION 'Sequence exceeds declared length';
    END IF;

    IF EXISTS (
        SELECT 1
        FROM jsonb_array_elements(NEW.input_vector) AS element(value)
        WHERE jsonb_typeof(element.value) <> 'number'
           OR (element.value #>> '{}')::numeric
              NOT BETWEEN -1e100 AND 1e100
    ) THEN
        RAISE EXCEPTION 'Input contains an invalid numerical value';
    END IF;

    RETURN NEW;
END;
$$;

CREATE TRIGGER trg_validate_sequence_step
BEFORE INSERT OR UPDATE ON sequence_steps
FOR EACH ROW
EXECUTE FUNCTION validate_sequence_step();

-- ==========================================================
-- 14. Sequence readiness
-- ==========================================================

CREATE FUNCTION validate_sequence_readiness(
    p_sequence_id BIGINT
)
RETURNS BOOLEAN
LANGUAGE plpgsql
AS $$
DECLARE
    expected_size INTEGER;
    actual_size INTEGER;
    total_steps INTEGER;
    first_step INTEGER;
    last_step INTEGER;
    declared_length INTEGER;
BEGIN
    SELECT expected_length
    INTO declared_length
    FROM sequences
    WHERE sequence_id = p_sequence_id;

    IF NOT FOUND THEN
        RAISE EXCEPTION 'Sequence not found';
    END IF;

    SELECT input_size
    INTO expected_size
    FROM sequence_datasets
    WHERE dataset_id = (
        SELECT dataset_id
        FROM sequences
        WHERE sequence_id = p_sequence_id
    );

    SELECT
        COUNT(*),
        MIN(timestep),
        MAX(timestep)
    INTO total_steps, first_step, last_step
    FROM sequence_steps
    WHERE sequence_id = p_sequence_id;

    IF total_steps = 0 THEN
        RETURN FALSE;
    END IF;

    IF first_step <> 0 OR last_step <> total_steps - 1 THEN
        RETURN FALSE;
    END IF;

    IF declared_length IS NOT NULL
       AND total_steps <> declared_length THEN
        RETURN FALSE;
    END IF;

    SELECT COUNT(*)
    INTO actual_size
    FROM sequence_steps ss
    WHERE ss.sequence_id = p_sequence_id
      AND jsonb_array_length(ss.input_vector) = expected_size;

    RETURN actual_size = total_steps;
END;
$$;

-- ==========================================================
-- 15. Inference session state transition
-- ==========================================================

CREATE FUNCTION advance_inference_session(
    p_session_id BIGINT,
    p_hidden_vector JSONB
)
RETURNS INTEGER
LANGUAGE plpgsql
AS $$
DECLARE
    next_timestep INTEGER;
    current_status session_status;
    max_length INTEGER;
    model_hidden_size INTEGER;
    model_version BIGINT;
BEGIN
    SELECT
        s.current_timestep,
        s.status,
        s.maximum_sequence_length,
        v.version_id,
        m.hidden_size
    INTO
        next_timestep,
        current_status,
        max_length,
        model_version,
        model_hidden_size
    FROM inference_sessions s
    JOIN model_versions v
        ON v.version_id = s.version_id
    JOIN rnn_models m
        ON m.model_id = v.model_id
    WHERE s.session_id = p_session_id
    FOR UPDATE OF s;

    IF NOT FOUND THEN
        RAISE EXCEPTION 'Inference session not found';
    END IF;

    IF current_status NOT IN ('ACTIVE', 'RESET') THEN
        RAISE EXCEPTION 'Session cannot process another timestep';
    END IF;

    IF next_timestep >= max_length THEN
        RAISE EXCEPTION 'Maximum sequence length exceeded';
    END IF;

    IF jsonb_typeof(p_hidden_vector) <> 'array'
       OR jsonb_array_length(p_hidden_vector) <> model_hidden_size THEN
        RAISE EXCEPTION 'Hidden-state dimension mismatch';
    END IF;

    IF EXISTS (
        SELECT 1
        FROM jsonb_array_elements(p_hidden_vector) AS element(value)
        WHERE jsonb_typeof(element.value) <> 'number'
           OR (element.value #>> '{}')::numeric
              NOT BETWEEN -1e100 AND 1e100
    ) THEN
        RAISE EXCEPTION 'Invalid hidden-state numerical value';
    END IF;

    next_timestep := next_timestep + 1;

    INSERT INTO hidden_state_snapshots (
        session_id,
        timestep,
        hidden_vector
    )
    VALUES (
        p_session_id,
        next_timestep,
        p_hidden_vector
    );

    UPDATE inference_sessions
    SET
        current_timestep = next_timestep,
        status = 'ACTIVE',
        last_activity_at = CURRENT_TIMESTAMP
    WHERE session_id = p_session_id;

    INSERT INTO rnn_events (
        session_id,
        event_type,
        event_details
    )
    VALUES (
        p_session_id,
        'TIMESTEP_PROCESSED',
        jsonb_build_object('timestep', next_timestep)
    );

    RETURN next_timestep;
END;
$$;

-- ==========================================================
-- 16. Session reset
-- ==========================================================

CREATE PROCEDURE reset_inference_session(
    p_session_id BIGINT
)
LANGUAGE plpgsql
AS $$
BEGIN
    UPDATE inference_sessions
    SET
        current_timestep = 0,
        status = 'RESET',
        last_activity_at = CURRENT_TIMESTAMP
    WHERE session_id = p_session_id
      AND status IN ('ACTIVE', 'RESET');

    IF NOT FOUND THEN
        RAISE EXCEPTION 'Session cannot be reset';
    END IF;

    -- Old snapshots remain available for audit.
    INSERT INTO rnn_events (
        session_id,
        event_type,
        event_details
    )
    VALUES (
        p_session_id,
        'SESSION_RESET',
        '{"reason":"Explicit reset"}'::jsonb
    );
END;
$$;

-- ==========================================================
-- 17. Prediction validation
-- ==========================================================

CREATE FUNCTION validate_prediction_completion()
RETURNS TRIGGER
LANGUAGE plpgsql
AS $$
DECLARE
    expected_size INTEGER;
    actual_size INTEGER;
BEGIN
    IF NEW.status = 'COMPLETED' THEN
        IF NEW.prediction IS NULL
           OR jsonb_typeof(NEW.prediction) <> 'array' THEN
            RAISE EXCEPTION 'Completed prediction requires an array';
        END IF;

        SELECT m.output_size
        INTO expected_size
        FROM model_versions v
        JOIN rnn_models m
            ON m.model_id = v.model_id
        WHERE v.version_id = NEW.version_id;

        actual_size := jsonb_array_length(NEW.prediction);

        IF actual_size <> expected_size THEN
            RAISE EXCEPTION 'Prediction dimension mismatch';
        END IF;

        IF EXISTS (
            SELECT 1
            FROM jsonb_array_elements(NEW.prediction) AS element(value)
            WHERE jsonb_typeof(element.value) <> 'number'
               OR (element.value #>> '{}')::numeric
                  NOT BETWEEN -1e100 AND 1e100
        ) THEN
            RAISE EXCEPTION 'Prediction contains invalid numbers';
        END IF;

        NEW.completed_at = CURRENT_TIMESTAMP;
        NEW.error_message = NULL;
    END IF;

    RETURN NEW;
END;
$$;

CREATE TRIGGER trg_validate_prediction
BEFORE INSERT OR UPDATE ON sequence_predictions
FOR EACH ROW
EXECUTE FUNCTION validate_prediction_completion();

-- ==========================================================
-- 18. Merge-free model deployment eligibility
-- ==========================================================

CREATE FUNCTION model_deployment_eligible(
    p_version_id BIGINT,
    p_minimum_accuracy NUMERIC DEFAULT 0.80
)
RETURNS BOOLEAN
LANGUAGE plpgsql
STABLE
AS $$
DECLARE
    current_status model_status;
    accuracy_value NUMERIC;
BEGIN
    SELECT m.status
    INTO current_status
    FROM model_versions v
    JOIN rnn_models m
        ON m.model_id = v.model_id
    WHERE v.version_id = p_version_id;

    IF NOT FOUND OR current_status <> 'VALIDATING' THEN
        RETURN FALSE;
    END IF;

    SELECT MAX(accuracy)
    INTO accuracy_value
    FROM model_evaluations
    WHERE version_id = p_version_id;

    RETURN accuracy_value IS NOT NULL
       AND accuracy_value >= p_minimum_accuracy;
END;
$$;

-- ==========================================================
-- 19. Reporting views
-- ==========================================================

CREATE VIEW sequence_dataset_statistics AS
SELECT
    d.dataset_id,
    d.dataset_name,
    COUNT(DISTINCT s.sequence_id) AS total_sequences,
    COUNT(ss.step_id) AS total_timesteps,
    ROUND(
        AVG(step_counts.sequence_length),
        2
    ) AS average_sequence_length
FROM sequence_datasets d
LEFT JOIN sequences s
    ON s.dataset_id = d.dataset_id
LEFT JOIN sequence_steps ss
    ON ss.sequence_id = s.sequence_id
LEFT JOIN (
    SELECT
        sequence_id,
        COUNT(*) AS sequence_length
    FROM sequence_steps
    GROUP BY sequence_id
) step_counts
    ON step_counts.sequence_id = s.sequence_id
GROUP BY d.dataset_id, d.dataset_name;

CREATE VIEW model_performance_report AS
SELECT
    m.model_name,
    v.version_number,
    e.accuracy,
    e.precision_score,
    e.recall_score,
    e.f1_score,
    e.mean_squared_error,
    e.evaluated_at
FROM model_evaluations e
JOIN model_versions v
    ON v.version_id = e.version_id
JOIN rnn_models m
    ON m.model_id = v.model_id;

CREATE VIEW active_session_report AS
SELECT
    session_id,
    session_reference,
    session_name,
    current_timestep,
    maximum_sequence_length,
    last_activity_at
FROM inference_sessions
WHERE status IN ('ACTIVE', 'RESET');

-- ==========================================================
-- 20. Sample models
-- ==========================================================

INSERT INTO rnn_models (
    model_name,
    architecture,
    input_size,
    hidden_size,
    output_size,
    maximum_sequence_length,
    learning_rate,
    gradient_clip,
    status
)
VALUES
(
    'SensorSequenceRNN',
    'VANILLA_RNN',
    2,
    3,
    1,
    1000,
    0.03000000,
    5.0,
    'VALIDATING'
),
(
    'TextSequenceRNN',
    'VANILLA_RNN',
    4,
    8,
    2,
    500,
    0.01000000,
    3.0,
    'DRAFT'
);

INSERT INTO model_versions (
    model_id,
    version_number,
    parameter_checksum,
    parameter_metadata,
    training_dataset_description
)
SELECT
    model_id,
    1,
    'sha256:sample-model-checksum',
    '{"initialization":"scaled_uniform","optimizer":"SGD"}',
    'Synthetic sensor sequence dataset'
FROM rnn_models
WHERE model_name = 'SensorSequenceRNN';

INSERT INTO model_versions (
    model_id,
    version_number,
    parameter_metadata
)
SELECT
    model_id,
    1,
    '{"initialization":"scaled_uniform"}'
FROM rnn_models
WHERE model_name = 'TextSequenceRNN';

-- ==========================================================
-- 21. Sample datasets
-- ==========================================================

INSERT INTO sequence_datasets (
    dataset_name,
    description,
    input_size,
    output_size,
    source_name
)
VALUES
(
    'SensorParityDataset',
    'Binary sensor sequence classification',
    2,
    1,
    'Synthetic'
),
(
    'TextTokenDataset',
    'Token sequence classification',
    4,
    2,
    'Synthetic'
);

INSERT INTO sequences (
    dataset_id,
    external_reference,
    sequence_label,
    expected_length,
    status
)
SELECT
    dataset_id,
    'SENSOR-001',
    '[1]'::jsonb,
    3,
    'READY'
FROM sequence_datasets
WHERE dataset_name = 'SensorParityDataset';

INSERT INTO sequences (
    dataset_id,
    external_reference,
    sequence_label,
    expected_length,
    status
)
SELECT
    dataset_id,
    'SENSOR-002',
    '[0]'::jsonb,
    3,
    'CREATED'
FROM sequence_datasets
WHERE dataset_name = 'SensorParityDataset';

-- ==========================================================
-- 22. Sample sequence inputs
-- ==========================================================

INSERT INTO sequence_steps (
    sequence_id,
    timestep,
    input_vector
)
SELECT
    s.sequence_id,
    data.timestep,
    data.input_vector
FROM sequences s
CROSS JOIN (
    VALUES
        (0, '[0.5, 0.2]'::jsonb),
        (1, '[0.1, 0.8]'::jsonb),
        (2, '[0.7, 0.4]'::jsonb)
) AS data(timestep, input_vector)
WHERE s.external_reference = 'SENSOR-001';

-- ==========================================================
-- 23. Sample evaluation data
-- ==========================================================

INSERT INTO model_evaluations (
    version_id,
    dataset_id,
    accuracy,
    precision_score,
    recall_score,
    f1_score,
    mean_squared_error
)
SELECT
    v.version_id,
    d.dataset_id,
    0.91,
    0.90,
    0.92,
    0.91,
    0.04
FROM model_versions v
JOIN rnn_models m
    ON m.model_id = v.model_id
CROSS JOIN sequence_datasets d
WHERE m.model_name = 'SensorSequenceRNN'
  AND d.dataset_name = 'SensorParityDataset';

-- ==========================================================
-- 24. Sample training record
-- ==========================================================

INSERT INTO training_runs (
    version_id,
    dataset_id,
    epoch_count,
    batch_size,
    optimizer,
    learning_rate,
    training_status,
    training_loss,
    validation_loss,
    started_at,
    completed_at
)
SELECT
    v.version_id,
    d.dataset_id,
    100,
    16,
    'SGD',
    0.03,
    'COMPLETED',
    0.082,
    0.095,
    CURRENT_TIMESTAMP - INTERVAL '2 hours',
    CURRENT_TIMESTAMP - INTERVAL '1 hour'
FROM model_versions v
JOIN rnn_models m
    ON m.model_id = v.model_id
CROSS JOIN sequence_datasets d
WHERE m.model_name = 'SensorSequenceRNN'
  AND d.dataset_name = 'SensorParityDataset';

-- ==========================================================
-- 25. Sample inference session
-- ==========================================================

INSERT INTO inference_sessions (
    session_reference,
    version_id,
    session_name,
    status,
    maximum_sequence_length
)
SELECT
    '11111111-1111-4111-8111-111111111111'::uuid,
    version_id,
    'Sensor Gateway 001',
    'ACTIVE',
    1000
FROM model_versions v
JOIN rnn_models m
    ON m.model_id = v.model_id
WHERE m.model_name = 'SensorSequenceRNN';

-- ==========================================================
-- 26. Transactional inference processing
-- ==========================================================

DO $$
DECLARE
    current_session BIGINT;
    current_timestep INTEGER;
BEGIN
    SELECT session_id
    INTO current_session
    FROM inference_sessions
    WHERE session_name = 'Sensor Gateway 001';

    -- A timestep and its hidden-state snapshot are committed together.
    current_timestep := advance_inference_session(
        current_session,
        '[0.15, 0.22, 0.31]'::jsonb
    );

    RAISE NOTICE 'Processed timestep %', current_timestep;
END;
$$;

-- ==========================================================
-- 27. Retrieval queries
-- ==========================================================

SELECT
    s.sequence_id,
    s.external_reference,
    s.sequence_label,
    s.status,
    COUNT(ss.step_id) AS number_of_steps
FROM sequences s
LEFT JOIN sequence_steps ss
    ON ss.sequence_id = s.sequence_id
GROUP BY s.sequence_id
ORDER BY s.sequence_id;

SELECT
    sequence_id,
    timestep,
    input_vector
FROM sequence_steps
WHERE sequence_id = (
    SELECT sequence_id
    FROM sequences
    WHERE external_reference = 'SENSOR-001'
)
ORDER BY timestep;

-- ==========================================================
-- 28. Validation queries
-- ==========================================================

SELECT
    sequence_id,
    validate_sequence_readiness(sequence_id) AS is_ready
FROM sequences;

SELECT
    session_id,
    current_timestep,
    maximum_sequence_length,
    status,
    current_timestep < maximum_sequence_length AS has_capacity
FROM inference_sessions;

-- ==========================================================
-- 29. Hidden-state inspection
-- ==========================================================

SELECT
    s.session_name,
    h.timestep,
    h.hidden_vector,
    h.created_at
FROM hidden_state_snapshots h
JOIN inference_sessions s
    ON s.session_id = h.session_id
ORDER BY s.session_name, h.timestep;

-- ==========================================================
-- 30. Aggregation and evaluation
-- ==========================================================

SELECT
    d.dataset_name,
    COUNT(DISTINCT s.sequence_id) AS sequence_count,
    COUNT(ss.step_id) AS timestep_count,
    AVG(jsonb_array_length(ss.input_vector)) AS average_input_dimension
FROM sequence_datasets d
LEFT JOIN sequences s
    ON s.dataset_id = d.dataset_id
LEFT JOIN sequence_steps ss
    ON ss.sequence_id = s.sequence_id
GROUP BY d.dataset_name;

SELECT
    model_name,
    version_number,
    accuracy,
    f1_score,
    mean_squared_error
FROM model_performance_report
ORDER BY accuracy DESC NULLS LAST;

-- ==========================================================
-- 31. Eligibility determination
-- ==========================================================

SELECT
    m.model_name,
    v.version_number,
    model_deployment_eligible(v.version_id, 0.85)
        AS deployment_eligible
FROM rnn_models m
JOIN model_versions v
    ON v.model_id = m.model_id;

-- ==========================================================
-- 32. Training monitoring
-- ==========================================================

SELECT
    training_status,
    COUNT(*) AS number_of_runs,
    AVG(training_loss) AS average_training_loss,
    AVG(validation_loss) AS average_validation_loss
FROM training_runs
GROUP BY training_status
ORDER BY training_status;

-- ==========================================================
-- 33. Operational reporting
-- ==========================================================

SELECT
    event_type,
    COUNT(*) AS event_count,
    MAX(created_at) AS latest_event
FROM rnn_events
GROUP BY event_type
ORDER BY event_count DESC;

SELECT *
FROM active_session_report;

SELECT *
FROM sequence_dataset_statistics;

-- ==========================================================
-- 34. Transaction rollback demonstration
-- ==========================================================

DO $$
DECLARE
    current_session BIGINT;
BEGIN
    SELECT session_id
    INTO current_session
    FROM inference_sessions
    WHERE session_name = 'Sensor Gateway 001';

    -- A savepoint is used to isolate an invalid operation.
    SAVEPOINT invalid_inference_attempt;

    BEGIN
        PERFORM advance_inference_session(
            current_session,
            '[0.1, 0.2]'::jsonb
        );
    EXCEPTION
        WHEN OTHERS THEN
            RAISE NOTICE 'Inference operation rejected: %', SQLERRM;
    END;
END;
$$;

COMMIT;
