/*
 * LSTM CELL STATE AND GATE MECHANISMS
 * PostgreSQL 14+
 *
 * Relational model for:
 * - LSTM model configurations
 * - Model versions
 * - Model parameters
 * - Sequence datasets
 * - Input timesteps
 * - Cell-state transitions
 * - Forget, input, candidate and output gates
 * - Hidden states
 * - Inference executions
 * - Numerical validation
 * - Model performance reporting
 *
 * Gate semantics:
 *
 * C(t) = f(t) * C(t-1) + i(t) * C_candidate(t)
 *
 * h(t) = o(t) * tanh(C(t))
 *
 * This database stores and audits inference results.
 * It does not execute matrix multiplication or train neural
 * network weights inside PostgreSQL.
 */

BEGIN;

CREATE SCHEMA IF NOT EXISTS lstm;

SET search_path TO lstm, public;

-- ---------------------------------------------------------
-- 1. Enumerated domain states
-- ---------------------------------------------------------

CREATE TYPE model_status AS ENUM (
    'DRAFT',
    'VALIDATED',
    'ACTIVE',
    'RETIRED',
    'FAILED'
);

CREATE TYPE execution_status AS ENUM (
    'QUEUED',
    'RUNNING',
    'COMPLETED',
    'FAILED',
    'CANCELLED'
);

CREATE TYPE gate_type AS ENUM (
    'FORGET',
    'INPUT',
    'CANDIDATE',
    'OUTPUT'
);

-- ---------------------------------------------------------
-- 2. Model registry
-- ---------------------------------------------------------

CREATE TABLE models (
    model_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    model_name VARCHAR(150) NOT NULL UNIQUE,

    input_size INTEGER NOT NULL
        CHECK (input_size > 0),

    hidden_size INTEGER NOT NULL
        CHECK (hidden_size > 0),

    maximum_sequence_length INTEGER NOT NULL DEFAULT 10000
        CHECK (maximum_sequence_length > 0),

    status model_status NOT NULL DEFAULT 'DRAFT',

    description TEXT,

    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,

    updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- ---------------------------------------------------------
-- 3. Model versions
-- ---------------------------------------------------------

CREATE TABLE model_versions (
    version_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    model_id BIGINT NOT NULL
        REFERENCES models(model_id),

    version_number INTEGER NOT NULL
        CHECK (version_number > 0),

    random_seed BIGINT NOT NULL,

    optimizer_name VARCHAR(80),

    learning_rate NUMERIC(12, 10)
        CHECK (
            learning_rate IS NULL OR
            learning_rate > 0
        ),

    training_loss NUMERIC(14, 10)
        CHECK (
            training_loss IS NULL OR
            training_loss >= 0
        ),

    validation_loss NUMERIC(14, 10)
        CHECK (
            validation_loss IS NULL OR
            validation_loss >= 0
        ),

    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,

    UNIQUE (model_id, version_number),

    UNIQUE (version_id, model_id)
);

-- ---------------------------------------------------------
-- 4. Model parameter registry
-- ---------------------------------------------------------

CREATE TABLE model_parameters (
    parameter_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    version_id BIGINT NOT NULL
        REFERENCES model_versions(version_id),

    gate gate_type NOT NULL,

    parameter_name VARCHAR(20) NOT NULL
        CHECK (
            parameter_name IN ('WEIGHT', 'BIAS')
        ),

    row_index INTEGER NOT NULL
        CHECK (row_index >= 0),

    column_index INTEGER NOT NULL DEFAULT 0
        CHECK (column_index >= 0),

    parameter_value DOUBLE PRECISION NOT NULL
        CHECK (
            parameter_value > '-Infinity'::DOUBLE PRECISION
            AND parameter_value < 'Infinity'::DOUBLE PRECISION
        ),

    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,

    UNIQUE (
        version_id,
        gate,
        parameter_name,
        row_index,
        column_index
    )
);

-- ---------------------------------------------------------
-- 5. Sequence datasets
-- ---------------------------------------------------------

CREATE TABLE sequence_datasets (
    dataset_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    dataset_name VARCHAR(150) NOT NULL UNIQUE,

    description TEXT,

    sequence_count INTEGER NOT NULL DEFAULT 0
        CHECK (sequence_count >= 0),

    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE sequences (
    sequence_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    dataset_id BIGINT NOT NULL
        REFERENCES sequence_datasets(dataset_id),

    external_reference VARCHAR(150),

    expected_class SMALLINT
        CHECK (expected_class IN (0, 1)),

    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,

    UNIQUE (dataset_id, external_reference)
);

-- ---------------------------------------------------------
-- 6. Input timestep storage
-- ---------------------------------------------------------

CREATE TABLE sequence_inputs (
    input_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    sequence_id BIGINT NOT NULL
        REFERENCES sequences(sequence_id)
        ON DELETE CASCADE,

    timestep INTEGER NOT NULL
        CHECK (timestep >= 0),

    input_vector DOUBLE PRECISION[] NOT NULL,

    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,

    UNIQUE (sequence_id, timestep),

    CHECK (cardinality(input_vector) > 0)
);

-- ---------------------------------------------------------
-- 7. Inference executions
-- ---------------------------------------------------------

CREATE TABLE inference_runs (
    run_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    version_id BIGINT NOT NULL
        REFERENCES model_versions(version_id),

    sequence_id BIGINT NOT NULL
        REFERENCES sequences(sequence_id),

    status execution_status NOT NULL DEFAULT 'QUEUED',

    predicted_class SMALLINT
        CHECK (predicted_class IN (0, 1)),

    prediction_probability DOUBLE PRECISION
        CHECK (
            prediction_probability IS NULL OR
            (
                prediction_probability >= 0
                AND prediction_probability <= 1
            )
        ),

    execution_started_at TIMESTAMPTZ,

    execution_completed_at TIMESTAMPTZ,

    error_message TEXT,

    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,

    UNIQUE (run_id, version_id),

    CHECK (
        execution_completed_at IS NULL OR
        execution_started_at IS NOT NULL
    ),

    CHECK (
        execution_completed_at IS NULL OR
        execution_completed_at >= execution_started_at
    )
);

-- ---------------------------------------------------------
-- 8. LSTM state transitions
-- ---------------------------------------------------------

CREATE TABLE state_transitions (
    transition_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    run_id BIGINT NOT NULL
        REFERENCES inference_runs(run_id)
        ON DELETE CASCADE,

    timestep INTEGER NOT NULL
        CHECK (timestep >= 0),

    previous_cell_state DOUBLE PRECISION[] NOT NULL,

    current_cell_state DOUBLE PRECISION[] NOT NULL,

    current_hidden_state DOUBLE PRECISION[] NOT NULL,

    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,

    UNIQUE (run_id, timestep),

    CHECK (cardinality(previous_cell_state) > 0),

    CHECK (cardinality(current_cell_state) > 0),

    CHECK (cardinality(current_hidden_state) > 0),

    CHECK (
        cardinality(previous_cell_state) =
        cardinality(current_cell_state)
    )
);

-- ---------------------------------------------------------
-- 9. Gate values
-- ---------------------------------------------------------

CREATE TABLE gate_observations (
    observation_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    transition_id BIGINT NOT NULL
        REFERENCES state_transitions(transition_id)
        ON DELETE CASCADE,

    gate gate_type NOT NULL,

    gate_values DOUBLE PRECISION[] NOT NULL,

    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,

    UNIQUE (transition_id, gate),

    CHECK (cardinality(gate_values) > 0)
);

-- ---------------------------------------------------------
-- 10. Automatic integrity validation
-- ---------------------------------------------------------

CREATE OR REPLACE FUNCTION validate_model_parameter()
RETURNS TRIGGER
LANGUAGE plpgsql
AS $$
DECLARE
    model_input_size INTEGER;
    model_hidden_size INTEGER;
BEGIN
    SELECT m.input_size, m.hidden_size
    INTO model_input_size, model_hidden_size
    FROM model_versions v
    JOIN models m ON m.model_id = v.model_id
    WHERE v.version_id = NEW.version_id;

    IF NOT FOUND THEN
        RAISE EXCEPTION 'Model version does not exist';
    END IF;

    IF NEW.row_index >= model_hidden_size THEN
        RAISE EXCEPTION 'Parameter row exceeds hidden size';
    END IF;

    IF NEW.parameter_name = 'WEIGHT'
       AND NEW.column_index >=
           model_input_size + model_hidden_size THEN
        RAISE EXCEPTION 'Weight column exceeds combined input size';
    END IF;

    IF NEW.parameter_name = 'BIAS'
       AND NEW.column_index <> 0 THEN
        RAISE EXCEPTION 'Bias column index must be zero';
    END IF;

    RETURN NEW;
END;
$$;

CREATE TRIGGER trg_validate_model_parameter
BEFORE INSERT OR UPDATE ON model_parameters
FOR EACH ROW
EXECUTE FUNCTION validate_model_parameter();

-- ---------------------------------------------------------
-- 11. Gate validation trigger
-- ---------------------------------------------------------

CREATE OR REPLACE FUNCTION validate_gate_observation()
RETURNS TRIGGER
LANGUAGE plpgsql
AS $$
DECLARE
    gate_value DOUBLE PRECISION;
    hidden_dimension INTEGER;
    observation_gate gate_type;
BEGIN
    SELECT cardinality(current_cell_state)
    INTO hidden_dimension
    FROM state_transitions
    WHERE transition_id = NEW.transition_id;

    IF NOT FOUND THEN
        RAISE EXCEPTION 'State transition does not exist';
    END IF;

    IF cardinality(NEW.gate_values) <> hidden_dimension THEN
        RAISE EXCEPTION 'Gate dimension differs from hidden dimension';
    END IF;

    IF NEW.gate = 'CANDIDATE' THEN
        IF EXISTS (
            SELECT 1
            FROM unnest(NEW.gate_values) AS value
            WHERE value < -1 OR value > 1
        ) THEN
            RAISE EXCEPTION 'Candidate values must be between -1 and 1';
        END IF;
    ELSE
        IF EXISTS (
            SELECT 1
            FROM unnest(NEW.gate_values) AS value
            WHERE value < 0 OR value > 1
        ) THEN
            RAISE EXCEPTION 'Gate values must be between 0 and 1';
        END IF;
    END IF;

    RETURN NEW;
END;
$$;

CREATE TRIGGER trg_validate_gate_observation
BEFORE INSERT OR UPDATE ON gate_observations
FOR EACH ROW
EXECUTE FUNCTION validate_gate_observation();

-- ---------------------------------------------------------
-- 12. State transition dimension validation
-- ---------------------------------------------------------

CREATE OR REPLACE FUNCTION validate_state_dimensions()
RETURNS TRIGGER
LANGUAGE plpgsql
AS $$
DECLARE
    expected_hidden INTEGER;
    current_model BIGINT;
BEGIN
    SELECT m.hidden_size, v.model_id
    INTO expected_hidden, current_model
    FROM inference_runs r
    JOIN model_versions v ON v.version_id = r.version_id
    JOIN models m ON m.model_id = v.model_id
    WHERE r.run_id = NEW.run_id;

    IF NOT FOUND THEN
        RAISE EXCEPTION 'Inference run does not exist';
    END IF;

    IF cardinality(NEW.current_cell_state) <> expected_hidden
       OR cardinality(NEW.previous_cell_state) <> expected_hidden
       OR cardinality(NEW.current_hidden_state) <> expected_hidden THEN
        RAISE EXCEPTION 'State dimension does not match model configuration';
    END IF;

    RETURN NEW;
END;
$$;

CREATE TRIGGER trg_validate_state_dimensions
BEFORE INSERT OR UPDATE ON state_transitions
FOR EACH ROW
EXECUTE FUNCTION validate_state_dimensions();

-- ---------------------------------------------------------
-- 13. Execution state management
-- ---------------------------------------------------------

CREATE OR REPLACE FUNCTION validate_execution_transition()
RETURNS TRIGGER
LANGUAGE plpgsql
AS $$
BEGIN
    IF OLD.status = 'COMPLETED'
       AND NEW.status <> 'COMPLETED' THEN
        RAISE EXCEPTION 'Completed executions cannot be reopened';
    END IF;

    IF OLD.status IN ('FAILED', 'CANCELLED')
       AND NEW.status <> OLD.status THEN
        RAISE EXCEPTION 'Terminal execution state cannot be changed';
    END IF;

    IF NEW.status = 'RUNNING'
       AND NEW.execution_started_at IS NULL THEN
        NEW.execution_started_at = CURRENT_TIMESTAMP;
    END IF;

    IF NEW.status IN ('COMPLETED', 'FAILED', 'CANCELLED')
       AND NEW.execution_completed_at IS NULL THEN
        NEW.execution_completed_at = CURRENT_TIMESTAMP;
    END IF;

    RETURN NEW;
END;
$$;

CREATE TRIGGER trg_execution_state
BEFORE UPDATE ON inference_runs
FOR EACH ROW
EXECUTE FUNCTION validate_execution_transition();

-- ---------------------------------------------------------
-- 14. Updated timestamp trigger
-- ---------------------------------------------------------

CREATE OR REPLACE FUNCTION update_modified_timestamp()
RETURNS TRIGGER
LANGUAGE plpgsql
AS $$
BEGIN
    NEW.updated_at = CURRENT_TIMESTAMP;
    RETURN NEW;
END;
$$;

CREATE TRIGGER trg_model_updated
BEFORE UPDATE ON models
FOR EACH ROW
EXECUTE FUNCTION update_modified_timestamp();

-- ---------------------------------------------------------
-- 15. Model eligibility function
-- ---------------------------------------------------------

CREATE OR REPLACE FUNCTION is_model_eligible(
    requested_version BIGINT
)
RETURNS BOOLEAN
LANGUAGE sql
STABLE
AS $$
    SELECT EXISTS (
        SELECT 1
        FROM model_versions v
        JOIN models m ON m.model_id = v.model_id
        WHERE v.version_id = requested_version
          AND m.status = 'ACTIVE'
          AND (
              SELECT COUNT(*)
              FROM model_parameters p
              WHERE p.version_id = v.version_id
                AND p.gate = 'FORGET'
                AND p.parameter_name = 'BIAS'
          ) = m.hidden_size
    );
$$;

-- ---------------------------------------------------------
-- 16. Reporting view
-- ---------------------------------------------------------

CREATE VIEW inference_summary AS
SELECT
    r.run_id,
    m.model_name,
    v.version_number,
    s.sequence_id,
    r.status,
    r.predicted_class,
    r.prediction_probability,
    COUNT(DISTINCT t.transition_id) AS processed_timesteps,
    MIN(r.execution_started_at) AS started_at,
    MAX(r.execution_completed_at) AS completed_at
FROM inference_runs r
JOIN model_versions v ON v.version_id = r.version_id
JOIN models m ON m.model_id = v.model_id
JOIN sequences s ON s.sequence_id = r.sequence_id
LEFT JOIN state_transitions t ON t.run_id = r.run_id
GROUP BY
    r.run_id,
    m.model_name,
    v.version_number,
    s.sequence_id,
    r.status,
    r.predicted_class,
    r.prediction_probability;

-- ---------------------------------------------------------
-- 17. Gate analytics view
-- ---------------------------------------------------------

CREATE VIEW gate_statistics AS
SELECT
    g.gate,
    COUNT(*) AS observations,
    AVG(values.value) AS average_activation,
    MIN(values.value) AS minimum_activation,
    MAX(values.value) AS maximum_activation
FROM gate_observations g
CROSS JOIN LATERAL unnest(g.gate_values) AS values(value)
GROUP BY g.gate;

-- ---------------------------------------------------------
-- 18. Performance indexes
-- ---------------------------------------------------------

CREATE INDEX idx_model_versions_model
    ON model_versions(model_id, version_number DESC);

CREATE INDEX idx_parameters_version_gate
    ON model_parameters(version_id, gate, parameter_name);

CREATE INDEX idx_sequences_dataset
    ON sequences(dataset_id);

CREATE INDEX idx_sequence_inputs_sequence
    ON sequence_inputs(sequence_id, timestep);

CREATE INDEX idx_runs_status_created
    ON inference_runs(status, created_at DESC);

CREATE INDEX idx_runs_version
    ON inference_runs(version_id);

CREATE INDEX idx_transitions_run_timestep
    ON state_transitions(run_id, timestep);

CREATE INDEX idx_gate_observations_gate
    ON gate_observations(gate);

-- ---------------------------------------------------------
-- 19. Sample model records
-- ---------------------------------------------------------

INSERT INTO models (
    model_name,
    input_size,
    hidden_size,
    maximum_sequence_length,
    status,
    description
)
VALUES
(
    'time-series-lstm',
    2,
    3,
    1000,
    'ACTIVE',
    'Sequential numerical signal processing'
),
(
    'experimental-lstm',
    4,
    5,
    500,
    'DRAFT',
    'Experimental model awaiting validation'
);

INSERT INTO model_versions (
    model_id,
    version_number,
    random_seed,
    optimizer_name,
    learning_rate,
    training_loss,
    validation_loss
)
SELECT
    model_id,
    1,
    42,
    'Adam',
    0.001,
    0.125,
    0.148
FROM models
WHERE model_name = 'time-series-lstm';

INSERT INTO model_versions (
    model_id,
    version_number,
    random_seed,
    optimizer_name,
    learning_rate
)
SELECT
    model_id,
    1,
    100,
    'Adam',
    0.001
FROM models
WHERE model_name = 'experimental-lstm';

-- ---------------------------------------------------------
-- 20. Sample parameter records
-- ---------------------------------------------------------

INSERT INTO model_parameters (
    version_id,
    gate,
    parameter_name,
    row_index,
    column_index,
    parameter_value
)
SELECT
    v.version_id,
    g.gate,
    'BIAS',
    r.row_index,
    0,
    CASE
        WHEN g.gate = 'FORGET' THEN 1.0
        ELSE 0.0
    END
FROM model_versions v
JOIN models m ON m.model_id = v.model_id
CROSS JOIN (
    VALUES
        ('FORGET'::gate_type),
        ('INPUT'::gate_type),
        ('CANDIDATE'::gate_type),
        ('OUTPUT'::gate_type)
) AS g(gate)
CROSS JOIN generate_series(
    0,
    2
) AS r(row_index)
WHERE m.model_name = 'time-series-lstm';

-- ---------------------------------------------------------
-- 21. Dataset and sample sequences
-- ---------------------------------------------------------

INSERT INTO sequence_datasets (
    dataset_name,
    description,
    sequence_count
)
VALUES (
    'sample-temporal-data',
    'Five-step numerical demonstration dataset',
    2
);

INSERT INTO sequences (
    dataset_id,
    external_reference,
    expected_class
)
SELECT
    dataset_id,
    'SEQ-001',
    1
FROM sequence_datasets
WHERE dataset_name = 'sample-temporal-data';

INSERT INTO sequences (
    dataset_id,
    external_reference,
    expected_class
)
SELECT
    dataset_id,
    'SEQ-002',
    0
FROM sequence_datasets
WHERE dataset_name = 'sample-temporal-data';

-- ---------------------------------------------------------
-- 22. Input data
-- ---------------------------------------------------------

INSERT INTO sequence_inputs (
    sequence_id,
    timestep,
    input_vector
)
SELECT
    s.sequence_id,
    sample.timestep,
    sample.input_vector
FROM sequences s
JOIN (
    VALUES
        ('SEQ-001', 0, ARRAY[0.2, 0.8]::DOUBLE PRECISION[]),
        ('SEQ-001', 1, ARRAY[0.4, 0.6]::DOUBLE PRECISION[]),
        ('SEQ-001', 2, ARRAY[0.7, 0.3]::DOUBLE PRECISION[]),
        ('SEQ-001', 3, ARRAY[0.9, 0.1]::DOUBLE PRECISION[]),
        ('SEQ-001', 4, ARRAY[0.5, 0.5]::DOUBLE PRECISION[]),
        ('SEQ-002', 0, ARRAY[0.1, 0.2]::DOUBLE PRECISION[]),
        ('SEQ-002', 1, ARRAY[0.2, 0.3]::DOUBLE PRECISION[])
) AS sample(reference, timestep, input_vector)
ON sample.reference = s.external_reference;

-- ---------------------------------------------------------
-- 23. Sample inference run
-- ---------------------------------------------------------

INSERT INTO inference_runs (
    version_id,
    sequence_id,
    status
)
SELECT
    v.version_id,
    s.sequence_id,
    'RUNNING'
FROM model_versions v
JOIN models m ON m.model_id = v.model_id
JOIN sequences s ON s.external_reference = 'SEQ-001'
WHERE m.model_name = 'time-series-lstm';

-- ---------------------------------------------------------
-- 24. Sample state transitions
-- ---------------------------------------------------------

INSERT INTO state_transitions (
    run_id,
    timestep,
    previous_cell_state,
    current_cell_state,
    current_hidden_state
)
SELECT
    r.run_id,
    sample.timestep,
    sample.previous_cell,
    sample.current_cell,
    sample.hidden_state
FROM inference_runs r
JOIN sequences s ON s.sequence_id = r.sequence_id
JOIN (
    VALUES
    (
        0,
        ARRAY[0.0, 0.0, 0.0]::DOUBLE PRECISION[],
        ARRAY[0.1, 0.2, 0.1]::DOUBLE PRECISION[],
        ARRAY[0.05, 0.10, 0.05]::DOUBLE PRECISION[]
    ),
    (
        1,
        ARRAY[0.1, 0.2, 0.1]::DOUBLE PRECISION[],
        ARRAY[0.2, 0.3, 0.2]::DOUBLE PRECISION[],
        ARRAY[0.10, 0.15, 0.10]::DOUBLE PRECISION[]
    )
) AS sample(
    timestep,
    previous_cell,
    current_cell,
    hidden_state
) ON TRUE
WHERE s.external_reference = 'SEQ-001';

-- ---------------------------------------------------------
-- 25. Sample gate observations
-- ---------------------------------------------------------

INSERT INTO gate_observations (
    transition_id,
    gate,
    gate_values
)
SELECT
    t.transition_id,
    sample.gate,
    sample.values
FROM state_transitions t
JOIN (
    VALUES
        ('FORGET'::gate_type, ARRAY[0.8, 0.7, 0.9]::DOUBLE PRECISION[]),
        ('INPUT'::gate_type, ARRAY[0.3, 0.4, 0.2]::DOUBLE PRECISION[]),
        ('CANDIDATE'::gate_type, ARRAY[0.2, 0.5, -0.1]::DOUBLE PRECISION[]),
        ('OUTPUT'::gate_type, ARRAY[0.6, 0.7, 0.5]::DOUBLE PRECISION[])
) AS sample(gate, values)
ON TRUE;

-- ---------------------------------------------------------
-- 26. Complete sample execution
-- ---------------------------------------------------------

UPDATE inference_runs
SET
    status = 'COMPLETED',
    predicted_class = 1,
    prediction_probability = 0.87,
    execution_started_at = CURRENT_TIMESTAMP - INTERVAL '2 seconds'
WHERE status = 'RUNNING';

-- ---------------------------------------------------------
-- 27. Retrieval: model and configuration
-- ---------------------------------------------------------

SELECT
    m.model_name,
    m.input_size,
    m.hidden_size,
    m.maximum_sequence_length,
    m.status,
    v.version_number,
    v.optimizer_name,
    v.learning_rate
FROM models m
JOIN model_versions v ON v.model_id = m.model_id
ORDER BY m.model_name, v.version_number;

-- ---------------------------------------------------------
-- 28. Retrieval: sequence and input values
-- ---------------------------------------------------------

SELECT
    s.external_reference,
    i.timestep,
    i.input_vector
FROM sequences s
JOIN sequence_inputs i ON i.sequence_id = s.sequence_id
ORDER BY s.sequence_id, i.timestep;

-- ---------------------------------------------------------
-- 29. Retrieval: state transitions
-- ---------------------------------------------------------

SELECT
    r.run_id,
    t.timestep,
    t.previous_cell_state,
    t.current_cell_state,
    t.current_hidden_state
FROM inference_runs r
JOIN state_transitions t ON t.run_id = r.run_id
ORDER BY r.run_id, t.timestep;

-- ---------------------------------------------------------
-- 30. Retrieval: gate observations
-- ---------------------------------------------------------

SELECT
    t.run_id,
    t.timestep,
    g.gate,
    g.gate_values
FROM gate_observations g
JOIN state_transitions t
    ON t.transition_id = g.transition_id
ORDER BY t.timestep, g.gate;

-- ---------------------------------------------------------
-- 31. Validation: gate activation ranges
-- ---------------------------------------------------------

SELECT
    observation_id,
    gate,
    gate_values,
    CASE
        WHEN gate = 'CANDIDATE'
            THEN 'CANDIDATE_RANGE'
        ELSE 'GATE_RANGE'
    END AS validation_rule
FROM gate_observations;

-- ---------------------------------------------------------
-- 32. Aggregation: gate statistics
-- ---------------------------------------------------------

SELECT *
FROM gate_statistics
ORDER BY gate;

-- ---------------------------------------------------------
-- 33. Evaluation: classification accuracy
-- ---------------------------------------------------------

SELECT
    COUNT(*) AS total_predictions,
    COUNT(*) FILTER (
        WHERE r.predicted_class = s.expected_class
    ) AS correct_predictions,
    ROUND(
        100.0 * COUNT(*) FILTER (
            WHERE r.predicted_class = s.expected_class
        ) / NULLIF(COUNT(*), 0),
        2
    ) AS accuracy_percentage
FROM inference_runs r
JOIN sequences s ON s.sequence_id = r.sequence_id
WHERE r.status = 'COMPLETED'
  AND s.expected_class IS NOT NULL;

-- ---------------------------------------------------------
-- 34. Reporting: execution overview
-- ---------------------------------------------------------

SELECT *
FROM inference_summary
ORDER BY run_id;

-- ---------------------------------------------------------
-- 35. Eligibility determination
-- ---------------------------------------------------------

SELECT
    v.version_id,
    m.model_name,
    m.status,
    is_model_eligible(v.version_id) AS eligible_for_inference
FROM model_versions v
JOIN models m ON m.model_id = v.model_id;

-- ---------------------------------------------------------
-- 36. Workflow processing: queue retrieval
-- ---------------------------------------------------------

SELECT
    run_id,
    version_id,
    sequence_id,
    status,
    created_at
FROM inference_runs
WHERE status = 'QUEUED'
ORDER BY created_at
FOR UPDATE SKIP LOCKED;

-- ---------------------------------------------------------
-- 37. Failed and incomplete execution report
-- ---------------------------------------------------------

SELECT
    run_id,
    status,
    error_message,
    created_at
FROM inference_runs
WHERE status IN ('FAILED', 'CANCELLED');

-- ---------------------------------------------------------
-- 38. Transaction handling demonstration
-- ---------------------------------------------------------

SAVEPOINT before_new_execution;

DO $$
DECLARE
    selected_version BIGINT;
    selected_sequence BIGINT;
BEGIN
    SELECT v.version_id
    INTO selected_version
    FROM model_versions v
    JOIN models m ON m.model_id = v.model_id
    WHERE m.model_name = 'time-series-lstm'
      AND m.status = 'ACTIVE'
    ORDER BY v.version_number DESC
    LIMIT 1;

    SELECT sequence_id
    INTO selected_sequence
    FROM sequences
    WHERE external_reference = 'SEQ-002';

    IF selected_version IS NULL OR selected_sequence IS NULL THEN
        RAISE EXCEPTION 'Execution prerequisites not satisfied';
    END IF;

    INSERT INTO inference_runs (
        version_id,
        sequence_id,
        status
    )
    VALUES (
        selected_version,
        selected_sequence,
        'QUEUED'
    );
END;
$$;

RELEASE SAVEPOINT before_new_execution;

COMMIT;

-- ---------------------------------------------------------
-- 39. Production security considerations
-- ---------------------------------------------------------

/*
 * The application role should receive only the required
 * SELECT and INSERT permissions.
 *
 * Model administration, parameter updates and execution
 * lifecycle changes should be separated into distinct roles.
 *
 * Gate arrays and input vectors may contain sensitive
 * operational or personal data.
 *
 * Production deployments should use:
 * - Least-privilege database roles
 * - TLS connections
 * - Encrypted backups
 * - Audit logging
 * - Retention policies
 * - Controlled model-version promotion
 * - Application-side input-size validation
 *
 * Array dimensions and cardinality checks do not replace
 * application-side numeric and model-version validation.
 */
