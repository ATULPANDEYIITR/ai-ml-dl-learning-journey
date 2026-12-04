/*
 * GRU and LSTM Research Experiment Management Database
 *
 * PostgreSQL implementation.
 *
 * Models:
 * - Recurrent architectures
 * - GRU and LSTM gates
 * - Model configurations
 * - Research datasets
 * - Experiment lifecycle
 * - Training runs
 * - Evaluation metrics
 * - Checkpoint metadata
 * - Validation policies
 * - Experiment approval
 * - Performance reporting
 *
 * The database stores experiment metadata and results.
 * It does not execute neural-network training.
 */

BEGIN;

CREATE SCHEMA IF NOT EXISTS recurrent_lab;

SET search_path TO recurrent_lab, public;

-- ==========================================================
-- 1. Enumerated domain types
-- ==========================================================

CREATE TYPE architecture_type AS ENUM (
    'GRU',
    'LSTM'
);

CREATE TYPE experiment_status AS ENUM (
    'CREATED',
    'VALIDATED',
    'RUNNING',
    'COMPLETED',
    'FAILED',
    'APPROVED'
);

CREATE TYPE gate_type AS ENUM (
    'RESET',
    'UPDATE',
    'FORGET',
    'INPUT',
    'OUTPUT',
    'CANDIDATE'
);

CREATE TYPE metric_type AS ENUM (
    'ACCURACY',
    'LOSS',
    'PRECISION',
    'RECALL',
    'F1_SCORE'
);

CREATE TYPE run_status AS ENUM (
    'PENDING',
    'RUNNING',
    'COMPLETED',
    'FAILED'
);

-- ==========================================================
-- 2. Research users
-- ==========================================================

CREATE TABLE research_users (
    user_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    username VARCHAR(100) NOT NULL UNIQUE,
    email VARCHAR(255) NOT NULL UNIQUE,
    role VARCHAR(30) NOT NULL
        CHECK (role IN ('RESEARCHER', 'REVIEWER', 'ADMIN')),
    active BOOLEAN NOT NULL DEFAULT TRUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- ==========================================================
-- 3. Dataset registry
-- ==========================================================

CREATE TABLE datasets (
    dataset_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    dataset_name VARCHAR(150) NOT NULL,
    version VARCHAR(40) NOT NULL,
    description TEXT,
    sample_count BIGINT NOT NULL CHECK (sample_count > 0),
    sequence_length INTEGER NOT NULL CHECK (sequence_length > 0),
    feature_count INTEGER NOT NULL CHECK (feature_count > 0),
    checksum VARCHAR(128) NOT NULL,
    registered_by BIGINT NOT NULL REFERENCES research_users(user_id),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    UNIQUE (dataset_name, version),
    UNIQUE (checksum)
);

-- ==========================================================
-- 4. Architecture registry
-- ==========================================================

CREATE TABLE architectures (
    architecture_id SMALLINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    architecture architecture_type NOT NULL UNIQUE,
    gate_count SMALLINT NOT NULL,
    maintains_separate_cell_state BOOLEAN NOT NULL,
    description TEXT NOT NULL,

    CHECK (
        (architecture = 'GRU' AND gate_count = 3
            AND maintains_separate_cell_state = FALSE)
        OR
        (architecture = 'LSTM' AND gate_count = 4
            AND maintains_separate_cell_state = TRUE)
    )
);

INSERT INTO architectures (
    architecture,
    gate_count,
    maintains_separate_cell_state,
    description
)
VALUES
(
    'GRU',
    3,
    FALSE,
    'Reset gate, update gate, and candidate hidden state.'
),
(
    'LSTM',
    4,
    TRUE,
    'Forget gate, input gate, output gate, and candidate cell state.'
)
ON CONFLICT (architecture) DO NOTHING;

-- ==========================================================
-- 5. Gate definitions
-- ==========================================================

CREATE TABLE gate_definitions (
    gate_id SMALLINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    architecture_id SMALLINT NOT NULL
        REFERENCES architectures(architecture_id),
    gate gate_type NOT NULL,
    activation VARCHAR(20) NOT NULL
        CHECK (activation IN ('SIGMOID', 'TANH')),
    mathematical_role TEXT NOT NULL,

    UNIQUE (architecture_id, gate)
);

INSERT INTO gate_definitions (
    architecture_id,
    gate,
    activation,
    mathematical_role
)
SELECT
    a.architecture_id,
    definition.gate,
    definition.activation,
    definition.role
FROM architectures a
CROSS JOIN (
    VALUES
    (
        'GRU'::architecture_type,
        'RESET'::gate_type,
        'SIGMOID',
        'Controls previous hidden-state contribution to the candidate.'
    ),
    (
        'GRU'::architecture_type,
        'UPDATE'::gate_type,
        'SIGMOID',
        'Controls interpolation between previous and candidate states.'
    ),
    (
        'GRU'::architecture_type,
        'CANDIDATE'::gate_type,
        'TANH',
        'Creates candidate hidden-state information.'
    ),
    (
        'LSTM'::architecture_type,
        'FORGET'::gate_type,
        'SIGMOID',
        'Controls retention of previous cell-state information.'
    ),
    (
        'LSTM'::architecture_type,
        'INPUT'::gate_type,
        'SIGMOID',
        'Controls candidate information entering the cell state.'
    ),
    (
        'LSTM'::architecture_type,
        'OUTPUT'::gate_type,
        'SIGMOID',
        'Controls information exposed as hidden state.'
    ),
    (
        'LSTM'::architecture_type,
        'CANDIDATE'::gate_type,
        'TANH',
        'Creates candidate cell-state information.'
    )
) AS definition(architecture, gate, activation, role)
ON definition.architecture = a.architecture
ON CONFLICT (architecture_id, gate) DO NOTHING;

-- ==========================================================
-- 6. Experiment registry
-- ==========================================================

CREATE TABLE experiments (
    experiment_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    experiment_name VARCHAR(180) NOT NULL,

    architecture_id SMALLINT NOT NULL
        REFERENCES architectures(architecture_id),

    dataset_id BIGINT NOT NULL
        REFERENCES datasets(dataset_id),

    owner_id BIGINT NOT NULL
        REFERENCES research_users(user_id),

    input_size INTEGER NOT NULL CHECK (input_size > 0),

    hidden_size INTEGER NOT NULL CHECK (hidden_size > 0),

    number_of_layers INTEGER NOT NULL DEFAULT 1
        CHECK (number_of_layers > 0),

    learning_rate NUMERIC(12, 10) NOT NULL
        CHECK (learning_rate > 0 AND learning_rate < 1),

    batch_size INTEGER NOT NULL CHECK (batch_size > 0),

    epochs INTEGER NOT NULL CHECK (epochs > 0),

    optimizer VARCHAR(40) NOT NULL
        CHECK (optimizer IN ('ADAM', 'SGD', 'RMSPROP')),

    dropout NUMERIC(5, 4) NOT NULL DEFAULT 0
        CHECK (dropout >= 0 AND dropout < 1),

    seed INTEGER NOT NULL DEFAULT 42,

    status experiment_status NOT NULL DEFAULT 'CREATED',

    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    failure_reason TEXT,

    UNIQUE (experiment_name, owner_id)
);

CREATE INDEX idx_experiments_architecture
    ON experiments (architecture_id, status);

CREATE INDEX idx_experiments_owner
    ON experiments (owner_id, created_at DESC);

CREATE INDEX idx_experiments_dataset
    ON experiments (dataset_id);

-- ==========================================================
-- 7. Experiment lifecycle audit
-- ==========================================================

CREATE TABLE experiment_events (
    event_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    experiment_id BIGINT NOT NULL
        REFERENCES experiments(experiment_id),

    previous_status experiment_status,

    new_status experiment_status NOT NULL,

    event_description TEXT NOT NULL,

    actor_id BIGINT REFERENCES research_users(user_id),

    event_time TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX idx_experiment_events_history
    ON experiment_events (experiment_id, event_time DESC);

-- ==========================================================
-- 8. Training runs
-- ==========================================================

CREATE TABLE training_runs (
    run_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    experiment_id BIGINT NOT NULL
        REFERENCES experiments(experiment_id),

    run_number INTEGER NOT NULL CHECK (run_number > 0),

    status run_status NOT NULL DEFAULT 'PENDING',

    started_at TIMESTAMPTZ,

    completed_at TIMESTAMPTZ,

    training_duration_seconds NUMERIC(14, 4)
        CHECK (training_duration_seconds >= 0),

    hardware_description VARCHAR(255),

    error_message TEXT,

    UNIQUE (experiment_id, run_number),

    CHECK (
        completed_at IS NULL
        OR started_at IS NOT NULL
    )
);

CREATE INDEX idx_training_runs_status
    ON training_runs (status, started_at DESC);

-- ==========================================================
-- 9. Evaluation metrics
-- ==========================================================

CREATE TABLE evaluation_metrics (
    metric_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    run_id BIGINT NOT NULL
        REFERENCES training_runs(run_id),

    metric metric_type NOT NULL,

    split VARCHAR(20) NOT NULL
        CHECK (split IN ('TRAIN', 'VALIDATION', 'TEST')),

    metric_value DOUBLE PRECISION NOT NULL,

    measured_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    UNIQUE (run_id, metric, split),

    CHECK (
        metric_value >= 0
        AND metric_value < 'Infinity'::DOUBLE PRECISION
        AND metric_value <> 'NaN'::DOUBLE PRECISION
    ),

    CHECK (
        metric <> 'LOSS'
        OR metric_value >= 0
    ),

    CHECK (
        metric = 'LOSS'
        OR metric_value <= 1
    )
);

CREATE INDEX idx_metrics_run
    ON evaluation_metrics (run_id, split);

CREATE INDEX idx_metrics_type
    ON evaluation_metrics (metric, metric_value DESC);

-- ==========================================================
-- 10. Model checkpoints
-- ==========================================================

CREATE TABLE model_checkpoints (
    checkpoint_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    run_id BIGINT NOT NULL
        REFERENCES training_runs(run_id),

    checkpoint_name VARCHAR(200) NOT NULL,

    storage_uri TEXT NOT NULL,

    checksum VARCHAR(128) NOT NULL,

    epoch INTEGER NOT NULL CHECK (epoch > 0),

    file_size_bytes BIGINT NOT NULL CHECK (file_size_bytes > 0),

    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    UNIQUE (run_id, checkpoint_name),
    UNIQUE (checksum)
);

-- ==========================================================
-- 11. Approval policies
-- ==========================================================

CREATE TABLE approval_policies (
    policy_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    policy_name VARCHAR(150) NOT NULL UNIQUE,

    minimum_accuracy DOUBLE PRECISION NOT NULL
        CHECK (minimum_accuracy BETWEEN 0 AND 1),

    maximum_loss DOUBLE PRECISION NOT NULL
        CHECK (maximum_loss >= 0),

    required_test_metrics SMALLINT NOT NULL DEFAULT 2
        CHECK (required_test_metrics > 0),

    require_completed_run BOOLEAN NOT NULL DEFAULT TRUE,

    active BOOLEAN NOT NULL DEFAULT TRUE,

    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE experiment_approvals (
    approval_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    experiment_id BIGINT NOT NULL
        REFERENCES experiments(experiment_id),

    policy_id BIGINT NOT NULL
        REFERENCES approval_policies(policy_id),

    reviewer_id BIGINT NOT NULL
        REFERENCES research_users(user_id),

    approved BOOLEAN NOT NULL,

    decision_reason TEXT NOT NULL,

    decided_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    UNIQUE (experiment_id, policy_id)
);

-- ==========================================================
-- 12. Experiment status integrity trigger
-- ==========================================================

CREATE OR REPLACE FUNCTION validate_experiment_transition()
RETURNS TRIGGER
LANGUAGE plpgsql
AS $$
DECLARE
    allowed BOOLEAN := FALSE;
BEGIN

    IF NEW.status = OLD.status THEN
        RETURN NEW;
    END IF;

    allowed :=
        CASE OLD.status

            WHEN 'CREATED' THEN
                NEW.status IN ('VALIDATED', 'FAILED')

            WHEN 'VALIDATED' THEN
                NEW.status IN ('RUNNING', 'FAILED')

            WHEN 'RUNNING' THEN
                NEW.status IN ('COMPLETED', 'FAILED')

            WHEN 'COMPLETED' THEN
                NEW.status IN ('APPROVED', 'FAILED')

            WHEN 'FAILED' THEN
                FALSE

            WHEN 'APPROVED' THEN
                FALSE

            ELSE FALSE
        END;

    IF NOT allowed THEN
        RAISE EXCEPTION
            'Invalid experiment transition: % -> %',
            OLD.status,
            NEW.status;
    END IF;

    IF NEW.status = 'FAILED'
       AND (
           NEW.failure_reason IS NULL
           OR LENGTH(TRIM(NEW.failure_reason)) = 0
       )
    THEN
        RAISE EXCEPTION
            'Failure reason is required.';
    END IF;

    NEW.updated_at := NOW();

    INSERT INTO experiment_events (
        experiment_id,
        previous_status,
        new_status,
        event_description
    )
    VALUES (
        OLD.experiment_id,
        OLD.status,
        NEW.status,
        'Experiment status changed.'
    );

    RETURN NEW;
END;
$$;

CREATE TRIGGER trg_experiment_transition
BEFORE UPDATE OF status ON experiments
FOR EACH ROW
EXECUTE FUNCTION validate_experiment_transition();

-- ==========================================================
-- 13. Training run validation
-- ==========================================================

CREATE OR REPLACE FUNCTION validate_training_run()
RETURNS TRIGGER
LANGUAGE plpgsql
AS $$
BEGIN

    IF NEW.status = 'RUNNING' THEN

        IF NEW.started_at IS NULL THEN
            NEW.started_at := NOW();
        END IF;

        IF NEW.completed_at IS NOT NULL THEN
            RAISE EXCEPTION
                'Running run cannot have a completion timestamp.';
        END IF;
    END IF;

    IF NEW.status = 'COMPLETED' THEN

        IF NEW.started_at IS NULL THEN
            RAISE EXCEPTION
                'Completed run requires a start timestamp.';
        END IF;

        IF NEW.completed_at IS NULL THEN
            NEW.completed_at := NOW();
        END IF;

        IF NEW.completed_at < NEW.started_at THEN
            RAISE EXCEPTION
                'Completion cannot precede start.';
        END IF;
    END IF;

    IF NEW.status = 'FAILED'
       AND (
           NEW.error_message IS NULL
           OR LENGTH(TRIM(NEW.error_message)) = 0
       )
    THEN
        RAISE EXCEPTION
            'Failed run requires an error message.';
    END IF;

    RETURN NEW;
END;
$$;

CREATE TRIGGER trg_training_run_validation
BEFORE INSERT OR UPDATE ON training_runs
FOR EACH ROW
EXECUTE FUNCTION validate_training_run();

-- ==========================================================
-- 14. Architecture-specific configuration validation
-- ==========================================================

CREATE OR REPLACE FUNCTION validate_experiment_configuration()
RETURNS TRIGGER
LANGUAGE plpgsql
AS $$
DECLARE
    dataset_features INTEGER;
BEGIN

    SELECT feature_count
    INTO dataset_features
    FROM datasets
    WHERE dataset_id = NEW.dataset_id;

    IF NOT FOUND THEN
        RAISE EXCEPTION 'Dataset does not exist.';
    END IF;

    IF NEW.input_size <> dataset_features THEN
        RAISE EXCEPTION
            'Input size % does not match dataset feature count %.',
            NEW.input_size,
            dataset_features;
    END IF;

    RETURN NEW;
END;
$$;

CREATE TRIGGER trg_configuration_validation
BEFORE INSERT OR UPDATE OF dataset_id, input_size
ON experiments
FOR EACH ROW
EXECUTE FUNCTION validate_experiment_configuration();

-- ==========================================================
-- 15. Approval evaluation function
-- ==========================================================

CREATE OR REPLACE FUNCTION evaluate_experiment_approval(
    p_experiment_id BIGINT,
    p_policy_id BIGINT
)
RETURNS TABLE (
    eligible BOOLEAN,
    accuracy_value DOUBLE PRECISION,
    loss_value DOUBLE PRECISION,
    explanation TEXT
)
LANGUAGE plpgsql
AS $$
DECLARE
    policy_record approval_policies%ROWTYPE;
    experiment_record experiments%ROWTYPE;
    latest_run BIGINT;
    accuracy_result DOUBLE PRECISION;
    loss_result DOUBLE PRECISION;
    metric_count INTEGER;
BEGIN

    SELECT *
    INTO policy_record
    FROM approval_policies
    WHERE policy_id = p_policy_id
      AND active = TRUE;

    IF NOT FOUND THEN
        RAISE EXCEPTION 'Active approval policy not found.';
    END IF;

    SELECT *
    INTO experiment_record
    FROM experiments
    WHERE experiment_id = p_experiment_id;

    IF NOT FOUND THEN
        RAISE EXCEPTION 'Experiment not found.';
    END IF;

    SELECT run_id
    INTO latest_run
    FROM training_runs
    WHERE experiment_id = p_experiment_id
      AND status = 'COMPLETED'
    ORDER BY completed_at DESC
    LIMIT 1;

    IF latest_run IS NULL THEN

        RETURN QUERY SELECT
            FALSE,
            NULL::DOUBLE PRECISION,
            NULL::DOUBLE PRECISION,
            'No completed training run exists.';

        RETURN;
    END IF;

    SELECT metric_value
    INTO accuracy_result
    FROM evaluation_metrics
    WHERE run_id = latest_run
      AND metric = 'ACCURACY'
      AND split = 'TEST';

    SELECT metric_value
    INTO loss_result
    FROM evaluation_metrics
    WHERE run_id = latest_run
      AND metric = 'LOSS'
      AND split = 'TEST';

    SELECT COUNT(*)
    INTO metric_count
    FROM evaluation_metrics
    WHERE run_id = latest_run
      AND split = 'TEST';

    IF accuracy_result IS NULL OR loss_result IS NULL THEN

        RETURN QUERY SELECT
            FALSE,
            accuracy_result,
            loss_result,
            'Required test metrics are missing.';

        RETURN;
    END IF;

    IF metric_count < policy_record.required_test_metrics THEN

        RETURN QUERY SELECT
            FALSE,
            accuracy_result,
            loss_result,
            'Insufficient test metrics.';

        RETURN;
    END IF;

    IF accuracy_result < policy_record.minimum_accuracy THEN

        RETURN QUERY SELECT
            FALSE,
            accuracy_result,
            loss_result,
            'Accuracy is below policy threshold.';

        RETURN;
    END IF;

    IF loss_result > policy_record.maximum_loss THEN

        RETURN QUERY SELECT
            FALSE,
            accuracy_result,
            loss_result,
            'Loss exceeds policy threshold.';

        RETURN;
    END IF;

    RETURN QUERY SELECT
        TRUE,
        accuracy_result,
        loss_result,
        'Experiment satisfies the approval policy.';
END;
$$;

-- ==========================================================
-- 16. Approval procedure
-- ==========================================================

CREATE OR REPLACE PROCEDURE approve_experiment(
    p_experiment_id BIGINT,
    p_policy_id BIGINT,
    p_reviewer_id BIGINT
)
LANGUAGE plpgsql
AS $$
DECLARE
    result RECORD;
    reviewer_role VARCHAR(30);
BEGIN

    SELECT role
    INTO reviewer_role
    FROM research_users
    WHERE user_id = p_reviewer_id
      AND active = TRUE;

    IF NOT FOUND THEN
        RAISE EXCEPTION 'Active reviewer not found.';
    END IF;

    IF reviewer_role NOT IN ('REVIEWER', 'ADMIN') THEN
        RAISE EXCEPTION
            'User does not have approval permission.';
    END IF;

    SELECT *
    INTO result
    FROM evaluate_experiment_approval(
        p_experiment_id,
        p_policy_id
    );

    IF NOT result.eligible THEN
        RAISE EXCEPTION
            'Approval rejected: %',
            result.explanation;
    END IF;

    INSERT INTO experiment_approvals (
        experiment_id,
        policy_id,
        reviewer_id,
        approved,
        decision_reason
    )
    VALUES (
        p_experiment_id,
        p_policy_id,
        p_reviewer_id,
        TRUE,
        result.explanation
    );

    UPDATE experiments
    SET status = 'APPROVED'
    WHERE experiment_id = p_experiment_id
      AND status = 'COMPLETED';

    IF NOT FOUND THEN
        RAISE EXCEPTION
            'Experiment is not in COMPLETED state.';
    END IF;
END;
$$;

-- ==========================================================
-- 17. Sample research records
-- ==========================================================

INSERT INTO research_users (
    username,
    email,
    role
)
VALUES
(
    'researcher_one',
    'researcher1@example.org',
    'RESEARCHER'
),
(
    'researcher_two',
    'researcher2@example.org',
    'RESEARCHER'
),
(
    'reviewer_one',
    'reviewer@example.org',
    'REVIEWER'
),
(
    'administrator',
    'admin@example.org',
    'ADMIN'
);

INSERT INTO datasets (
    dataset_name,
    version,
    description,
    sample_count,
    sequence_length,
    feature_count,
    checksum,
    registered_by
)
VALUES
(
    'Sequential Classification Dataset',
    '1.0',
    'Synthetic binary sequential classification dataset.',
    1200,
    20,
    1,
    'dataset-sha256-gru-001',
    1
);

INSERT INTO approval_policies (
    policy_name,
    minimum_accuracy,
    maximum_loss,
    required_test_metrics,
    require_completed_run
)
VALUES
(
    'Research Model Acceptance',
    0.80,
    0.60,
    2,
    TRUE
);

-- ==========================================================
-- 18. Create experiments
-- ==========================================================

INSERT INTO experiments (
    experiment_name,
    architecture_id,
    dataset_id,
    owner_id,
    input_size,
    hidden_size,
    number_of_layers,
    learning_rate,
    batch_size,
    epochs,
    optimizer
)
SELECT
    'GRU Baseline',
    architecture_id,
    1,
    1,
    1,
    32,
    1,
    0.001,
    64,
    10,
    'ADAM'
FROM architectures
WHERE architecture = 'GRU';

INSERT INTO experiments (
    experiment_name,
    architecture_id,
    dataset_id,
    owner_id,
    input_size,
    hidden_size,
    number_of_layers,
    learning_rate,
    batch_size,
    epochs,
    optimizer
)
SELECT
    'LSTM Baseline',
    architecture_id,
    1,
    2,
    1,
    32,
    1,
    0.001,
    64,
    10,
    'ADAM'
FROM architectures
WHERE architecture = 'LSTM';

-- ==========================================================
-- 19. Start experiments
-- ==========================================================

UPDATE experiments
SET status = 'VALIDATED'
WHERE experiment_name IN ('GRU Baseline', 'LSTM Baseline');

UPDATE experiments
SET status = 'RUNNING'
WHERE experiment_name IN ('GRU Baseline', 'LSTM Baseline');

-- ==========================================================
-- 20. Register training runs
-- ==========================================================

INSERT INTO training_runs (
    experiment_id,
    run_number,
    status,
    hardware_description
)
SELECT
    experiment_id,
    1,
    'RUNNING',
    'CPU experiment environment'
FROM experiments
WHERE experiment_name IN ('GRU Baseline', 'LSTM Baseline');

UPDATE training_runs
SET
    status = 'COMPLETED',
    completed_at = NOW(),
    training_duration_seconds = 12.5
WHERE run_id = 1;

UPDATE training_runs
SET
    status = 'COMPLETED',
    completed_at = NOW(),
    training_duration_seconds = 15.8
WHERE run_id = 2;

-- ==========================================================
-- 21. Register evaluation metrics
-- ==========================================================

INSERT INTO evaluation_metrics (
    run_id,
    metric,
    split,
    metric_value
)
VALUES
(1, 'ACCURACY', 'TEST', 0.89),
(1, 'LOSS', 'TEST', 0.31),
(1, 'PRECISION', 'TEST', 0.88),
(1, 'RECALL', 'TEST', 0.90),
(1, 'F1_SCORE', 'TEST', 0.89),

(2, 'ACCURACY', 'TEST', 0.92),
(2, 'LOSS', 'TEST', 0.26),
(2, 'PRECISION', 'TEST', 0.91),
(2, 'RECALL', 'TEST', 0.93),
(2, 'F1_SCORE', 'TEST', 0.92);

-- ==========================================================
-- 22. Register checkpoints
-- ==========================================================

INSERT INTO model_checkpoints (
    run_id,
    checkpoint_name,
    storage_uri,
    checksum,
    epoch,
    file_size_bytes
)
VALUES
(
    1,
    'gru-best',
    's3://research-models/gru/best.pt',
    'checkpoint-gru-sha256',
    10,
    250000
),
(
    2,
    'lstm-best',
    's3://research-models/lstm/best.pt',
    'checkpoint-lstm-sha256',
    10,
    310000
);

-- ==========================================================
-- 23. Complete experiment lifecycle
-- ==========================================================

UPDATE experiments
SET status = 'COMPLETED'
WHERE experiment_name IN ('GRU Baseline', 'LSTM Baseline');

-- ==========================================================
-- 24. Approval processing
-- ==========================================================

CALL approve_experiment(1, 1, 3);
CALL approve_experiment(2, 1, 3);

-- ==========================================================
-- 25. Architecture and gate retrieval
-- ==========================================================

SELECT
    a.architecture,
    a.gate_count,
    a.maintains_separate_cell_state,
    g.gate,
    g.activation,
    g.mathematical_role
FROM architectures a
JOIN gate_definitions g
    ON g.architecture_id = a.architecture_id
ORDER BY a.architecture, g.gate;

-- ==========================================================
-- 26. Experiment retrieval
-- ==========================================================

SELECT
    e.experiment_id,
    e.experiment_name,
    a.architecture,
    e.hidden_size,
    e.learning_rate,
    e.status,
    u.username,
    d.dataset_name
FROM experiments e
JOIN architectures a
    ON a.architecture_id = e.architecture_id
JOIN research_users u
    ON u.user_id = e.owner_id
JOIN datasets d
    ON d.dataset_id = e.dataset_id
ORDER BY e.experiment_id;

-- ==========================================================
-- 27. Metric aggregation
-- ==========================================================

SELECT
    a.architecture,
    m.metric,
    ROUND(AVG(m.metric_value)::NUMERIC, 4) AS average_value,
    COUNT(*) AS experiment_count
FROM evaluation_metrics m
JOIN training_runs r
    ON r.run_id = m.run_id
JOIN experiments e
    ON e.experiment_id = r.experiment_id
JOIN architectures a
    ON a.architecture_id = e.architecture_id
WHERE m.split = 'TEST'
GROUP BY a.architecture, m.metric
ORDER BY a.architecture, m.metric;

-- ==========================================================
-- 28. Architecture performance comparison
-- ==========================================================

SELECT
    a.architecture,
    ROUND(
        AVG(m.metric_value)::NUMERIC,
        4
    ) AS average_test_accuracy
FROM architectures a
JOIN experiments e
    ON e.architecture_id = a.architecture_id
JOIN training_runs r
    ON r.experiment_id = e.experiment_id
JOIN evaluation_metrics m
    ON m.run_id = r.run_id
WHERE m.metric = 'ACCURACY'
  AND m.split = 'TEST'
  AND r.status = 'COMPLETED'
GROUP BY a.architecture
ORDER BY average_test_accuracy DESC;

-- ==========================================================
-- 29. Approval eligibility evaluation
-- ==========================================================

SELECT
    e.experiment_name,
    a.architecture,
    result.eligible,
    result.accuracy_value,
    result.loss_value,
    result.explanation
FROM experiments e
JOIN architectures a
    ON a.architecture_id = e.architecture_id
CROSS JOIN LATERAL evaluate_experiment_approval(
    e.experiment_id,
    1
) AS result
ORDER BY e.experiment_id;

-- ==========================================================
-- 30. Experiment audit report
-- ==========================================================

SELECT
    e.experiment_name,
    ev.previous_status,
    ev.new_status,
    ev.event_description,
    ev.event_time
FROM experiment_events ev
JOIN experiments e
    ON e.experiment_id = ev.experiment_id
ORDER BY ev.event_time;

-- ==========================================================
-- 31. Checkpoint retrieval
-- ==========================================================

SELECT
    e.experiment_name,
    a.architecture,
    c.checkpoint_name,
    c.storage_uri,
    c.epoch,
    c.file_size_bytes
FROM model_checkpoints c
JOIN training_runs r
    ON r.run_id = c.run_id
JOIN experiments e
    ON e.experiment_id = r.experiment_id
JOIN architectures a
    ON a.architecture_id = e.architecture_id;

-- ==========================================================
-- 32. Failure handling demonstration
-- ==========================================================

INSERT INTO experiments (
    experiment_name,
    architecture_id,
    dataset_id,
    owner_id,
    input_size,
    hidden_size,
    learning_rate,
    batch_size,
    epochs,
    optimizer
)
SELECT
    'GRU Failed Training Test',
    architecture_id,
    1,
    1,
    1,
    32,
    0.001,
    64,
    5,
    'ADAM'
FROM architectures
WHERE architecture = 'GRU';

UPDATE experiments
SET status = 'FAILED',
    failure_reason = 'Training stopped after numerical instability.'
WHERE experiment_name = 'GRU Failed Training Test';

-- ==========================================================
-- 33. Reporting view
-- ==========================================================

CREATE OR REPLACE VIEW experiment_performance_report AS
SELECT
    e.experiment_id,
    e.experiment_name,
    a.architecture,
    e.hidden_size,
    e.number_of_layers,
    e.learning_rate,
    e.status,
    d.dataset_name,
    MAX(
        CASE
            WHEN m.metric = 'ACCURACY'
                AND m.split = 'TEST'
            THEN m.metric_value
        END
    ) AS test_accuracy,
    MAX(
        CASE
            WHEN m.metric = 'LOSS'
                AND m.split = 'TEST'
            THEN m.metric_value
        END
    ) AS test_loss,
    MAX(
        CASE
            WHEN m.metric = 'F1_SCORE'
                AND m.split = 'TEST'
            THEN m.metric_value
        END
    ) AS test_f1
FROM experiments e
JOIN architectures a
    ON a.architecture_id = e.architecture_id
JOIN datasets d
    ON d.dataset_id = e.dataset_id
LEFT JOIN training_runs r
    ON r.experiment_id = e.experiment_id
    AND r.status = 'COMPLETED'
LEFT JOIN evaluation_metrics m
    ON m.run_id = r.run_id
GROUP BY
    e.experiment_id,
    e.experiment_name,
    a.architecture,
    e.hidden_size,
    e.number_of_layers,
    e.learning_rate,
    e.status,
    d.dataset_name;

SELECT *
FROM experiment_performance_report
ORDER BY architecture, test_accuracy DESC NULLS LAST;

-- ==========================================================
-- 34. Database integrity checks
-- ==========================================================

-- Identify experiments without completed training runs.
SELECT
    e.experiment_id,
    e.experiment_name,
    e.status
FROM experiments e
WHERE NOT EXISTS (
    SELECT 1
    FROM training_runs r
    WHERE r.experiment_id = e.experiment_id
      AND r.status = 'COMPLETED'
);

-- Identify missing required test metrics.
SELECT
    r.run_id,
    e.experiment_name
FROM training_runs r
JOIN experiments e
    ON e.experiment_id = r.experiment_id
WHERE r.status = 'COMPLETED'
  AND NOT EXISTS (
      SELECT 1
      FROM evaluation_metrics m
      WHERE m.run_id = r.run_id
        AND m.metric = 'ACCURACY'
        AND m.split = 'TEST'
  );

COMMIT;
