-- ============================================================
-- VANISHING GRADIENTS, EXPLODING GRADIENTS AND RNN LIMITATIONS
-- PostgreSQL 15+
--
-- Relational training experiment and numerical stability system.
--
-- Models:
-- 1. Neural network architectures.
-- 2. Training experiments.
-- 3. Recurrent sequence configurations.
-- 4. Layer-level gradient measurements.
-- 5. Training epochs.
-- 6. Gradient stability classification.
-- 7. Gradient clipping interventions.
-- 8. Training update authorization.
-- 9. Experiment reporting.
-- ============================================================

BEGIN;

CREATE SCHEMA IF NOT EXISTS neural_stability;

SET search_path TO neural_stability, public;

-- ------------------------------------------------------------
-- 1. DOMAIN TYPES
-- ------------------------------------------------------------

CREATE TYPE architecture_type AS ENUM (
    'VANILLA_RNN',
    'LSTM',
    'GRU',
    'TRANSFORMER'
);

CREATE TYPE gradient_condition AS ENUM (
    'VANISHING',
    'STABLE',
    'EXPLODING',
    'INVALID'
);

CREATE TYPE intervention_type AS ENUM (
    'NONE',
    'GLOBAL_NORM_CLIPPING',
    'VALUE_CLIPPING',
    'ORTHOGONAL_INITIALIZATION',
    'GATED_RECURRENCE',
    'NORMALIZATION',
    'TRUNCATED_BPTT',
    'LEARNING_RATE_REDUCTION'
);

CREATE TYPE training_status AS ENUM (
    'RUNNING',
    'COMPLETED',
    'FAILED',
    'CANCELLED'
);

CREATE TYPE update_decision AS ENUM (
    'ACCEPTED',
    'CLIPPED',
    'REJECTED'
);

-- ------------------------------------------------------------
-- 2. ARCHITECTURES
-- ------------------------------------------------------------

CREATE TABLE architectures (
    architecture_id BIGINT GENERATED ALWAYS AS IDENTITY
        PRIMARY KEY,

    architecture_name VARCHAR(100) NOT NULL UNIQUE,

    architecture_type architecture_type NOT NULL,

    description TEXT NOT NULL,

    supports_gating BOOLEAN NOT NULL DEFAULT FALSE,

    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

INSERT INTO architectures (
    architecture_name,
    architecture_type,
    description,
    supports_gating
)
VALUES
(
    'Vanilla RNN',
    'VANILLA_RNN',
    'Basic recurrent network using repeated state transformations.',
    FALSE
),
(
    'Long Short-Term Memory',
    'LSTM',
    'Gated recurrent architecture using cell state and memory gates.',
    TRUE
),
(
    'Gated Recurrent Unit',
    'GRU',
    'Recurrent architecture using update and reset gates.',
    TRUE
),
(
    'Transformer Encoder',
    'TRANSFORMER',
    'Attention-based sequence model without conventional recurrent state propagation.',
    FALSE
);

-- ------------------------------------------------------------
-- 3. TRAINING EXPERIMENTS
-- ------------------------------------------------------------

CREATE TABLE experiments (
    experiment_id BIGINT GENERATED ALWAYS AS IDENTITY
        PRIMARY KEY,

    experiment_name VARCHAR(150) NOT NULL UNIQUE,

    architecture_id BIGINT NOT NULL
        REFERENCES architectures(architecture_id),

    sequence_length INTEGER NOT NULL
        CHECK (sequence_length > 0),

    input_dimension INTEGER NOT NULL
        CHECK (input_dimension > 0),

    hidden_dimension INTEGER NOT NULL
        CHECK (hidden_dimension > 0),

    learning_rate DOUBLE PRECISION NOT NULL
        CHECK (
            learning_rate > 0
            AND learning_rate < 'Infinity'::DOUBLE PRECISION
        ),

    recurrent_weight DOUBLE PRECISION NOT NULL
        CHECK (
            recurrent_weight > '-Infinity'::DOUBLE PRECISION
            AND recurrent_weight < 'Infinity'::DOUBLE PRECISION
        ),

    gradient_clip_threshold DOUBLE PRECISION NOT NULL
        CHECK (
            gradient_clip_threshold > 0
            AND gradient_clip_threshold < 'Infinity'::DOUBLE PRECISION
        ),

    vanishing_threshold DOUBLE PRECISION NOT NULL DEFAULT 0.00001
        CHECK (vanishing_threshold > 0),

    exploding_threshold DOUBLE PRECISION NOT NULL DEFAULT 10.0
        CHECK (exploding_threshold > 0),

    intervention intervention_type NOT NULL DEFAULT 'NONE',

    status training_status NOT NULL DEFAULT 'RUNNING',

    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    CHECK (exploding_threshold > vanishing_threshold)
);

-- ------------------------------------------------------------
-- 4. TRAINING EPOCHS
-- ------------------------------------------------------------

CREATE TABLE training_epochs (
    epoch_id BIGINT GENERATED ALWAYS AS IDENTITY
        PRIMARY KEY,

    experiment_id BIGINT NOT NULL
        REFERENCES experiments(experiment_id)
        ON DELETE CASCADE,

    epoch_number INTEGER NOT NULL
        CHECK (epoch_number > 0),

    training_loss DOUBLE PRECISION NOT NULL
        CHECK (
            training_loss >= 0
            AND training_loss < 'Infinity'::DOUBLE PRECISION
        ),

    validation_loss DOUBLE PRECISION
        CHECK (
            validation_loss IS NULL
            OR (
                validation_loss >= 0
                AND validation_loss < 'Infinity'::DOUBLE PRECISION
            )
        ),

    learning_rate DOUBLE PRECISION NOT NULL
        CHECK (learning_rate > 0),

    completed_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    UNIQUE (experiment_id, epoch_number)
);

-- ------------------------------------------------------------
-- 5. LAYER-LEVEL GRADIENT MEASUREMENTS
-- ------------------------------------------------------------

CREATE TABLE gradient_measurements (
    measurement_id BIGINT GENERATED ALWAYS AS IDENTITY
        PRIMARY KEY,

    epoch_id BIGINT NOT NULL
        REFERENCES training_epochs(epoch_id)
        ON DELETE CASCADE,

    layer_index INTEGER NOT NULL
        CHECK (layer_index >= 0),

    layer_name VARCHAR(100) NOT NULL,

    gradient_norm DOUBLE PRECISION NOT NULL
        CHECK (
            gradient_norm >= 0
            AND gradient_norm < 'Infinity'::DOUBLE PRECISION
        ),

    mean_gradient DOUBLE PRECISION NOT NULL,

    maximum_absolute_gradient DOUBLE PRECISION NOT NULL
        CHECK (maximum_absolute_gradient >= 0),

    minimum_absolute_gradient DOUBLE PRECISION NOT NULL
        CHECK (minimum_absolute_gradient >= 0),

    condition gradient_condition NOT NULL,

    UNIQUE (epoch_id, layer_index)
);

-- ------------------------------------------------------------
-- 6. GRADIENT INTERVENTIONS
-- ------------------------------------------------------------

CREATE TABLE interventions (
    intervention_id BIGINT GENERATED ALWAYS AS IDENTITY
        PRIMARY KEY,

    experiment_id BIGINT NOT NULL
        REFERENCES experiments(experiment_id)
        ON DELETE CASCADE,

    intervention intervention_type NOT NULL,

    threshold DOUBLE PRECISION,

    description TEXT NOT NULL,

    applied_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    CHECK (
        threshold IS NULL
        OR (
            threshold > 0
            AND threshold < 'Infinity'::DOUBLE PRECISION
        )
    )
);

-- ------------------------------------------------------------
-- 7. UPDATE DECISIONS
-- ------------------------------------------------------------

CREATE TABLE update_decisions (
    decision_id BIGINT GENERATED ALWAYS AS IDENTITY
        PRIMARY KEY,

    epoch_id BIGINT NOT NULL
        REFERENCES training_epochs(epoch_id)
        ON DELETE CASCADE,

    original_gradient_norm DOUBLE PRECISION NOT NULL
        CHECK (original_gradient_norm >= 0),

    effective_gradient_norm DOUBLE PRECISION NOT NULL
        CHECK (effective_gradient_norm >= 0),

    decision update_decision NOT NULL,

    reason TEXT NOT NULL,

    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    CHECK (
        effective_gradient_norm <= original_gradient_norm
        OR decision = 'ACCEPTED'
    )
);

-- ------------------------------------------------------------
-- 8. PERFORMANCE INDEXES
-- ------------------------------------------------------------

CREATE INDEX idx_experiments_architecture
    ON experiments(architecture_id);

CREATE INDEX idx_experiments_status
    ON experiments(status);

CREATE INDEX idx_epochs_experiment
    ON training_epochs(experiment_id, epoch_number);

CREATE INDEX idx_gradient_condition
    ON gradient_measurements(condition);

CREATE INDEX idx_gradient_epoch
    ON gradient_measurements(epoch_id);

CREATE INDEX idx_interventions_experiment
    ON interventions(experiment_id, applied_at DESC);

CREATE INDEX idx_update_decision_epoch
    ON update_decisions(epoch_id);

-- ------------------------------------------------------------
-- 9. SAMPLE EXPERIMENTS
-- ------------------------------------------------------------

INSERT INTO experiments (
    experiment_name,
    architecture_id,
    sequence_length,
    input_dimension,
    hidden_dimension,
    learning_rate,
    recurrent_weight,
    gradient_clip_threshold,
    intervention
)
SELECT
    sample.experiment_name,
    architecture.architecture_id,
    sample.sequence_length,
    sample.input_dimension,
    sample.hidden_dimension,
    sample.learning_rate,
    sample.recurrent_weight,
    sample.clip_threshold,
    sample.intervention
FROM (
    VALUES
    (
        'RNN_Vanishing_Experiment',
        'Vanilla RNN',
        100,
        8,
        64,
        0.001,
        0.5,
        1.0,
        'NONE'::intervention_type
    ),
    (
        'RNN_Exploding_Experiment',
        'Vanilla RNN',
        50,
        8,
        64,
        0.01,
        1.5,
        1.0,
        'GLOBAL_NORM_CLIPPING'::intervention_type
    ),
    (
        'LSTM_Long_Sequence',
        'Long Short-Term Memory',
        500,
        16,
        128,
        0.001,
        0.95,
        1.0,
        'GATED_RECURRENCE'::intervention_type
    ),
    (
        'GRU_Long_Sequence',
        'Gated Recurrent Unit',
        300,
        16,
        96,
        0.001,
        0.9,
        1.0,
        'GATED_RECURRENCE'::intervention_type
    ),
    (
        'Transformer_Sequence',
        'Transformer Encoder',
        500,
        16,
        128,
        0.0001,
        1.0,
        1.0,
        'NORMALIZATION'::intervention_type
    )
) AS sample(
    experiment_name,
    architecture_name,
    sequence_length,
    input_dimension,
    hidden_dimension,
    learning_rate,
    recurrent_weight,
    clip_threshold,
    intervention
)
JOIN architectures AS architecture
    ON architecture.architecture_name = sample.architecture_name;

-- ------------------------------------------------------------
-- 10. GRADIENT CLASSIFICATION FUNCTION
-- ------------------------------------------------------------

CREATE OR REPLACE FUNCTION classify_gradient(
    p_gradient_norm DOUBLE PRECISION,
    p_vanishing_threshold DOUBLE PRECISION,
    p_exploding_threshold DOUBLE PRECISION
)
RETURNS gradient_condition
LANGUAGE plpgsql
IMMUTABLE
AS $$
BEGIN
    IF
        p_gradient_norm IS NULL
        OR p_vanishing_threshold IS NULL
        OR p_exploding_threshold IS NULL
        OR p_vanishing_threshold <= 0
        OR p_exploding_threshold <= p_vanishing_threshold
        OR p_gradient_norm < 0
        OR p_gradient_norm = 'Infinity'::DOUBLE PRECISION
        OR p_gradient_norm = 'NaN'::DOUBLE PRECISION
    THEN
        RETURN 'INVALID';
    END IF;

    IF p_gradient_norm < p_vanishing_threshold THEN
        RETURN 'VANISHING';
    ELSIF p_gradient_norm > p_exploding_threshold THEN
        RETURN 'EXPLODING';
    ELSE
        RETURN 'STABLE';
    END IF;
END;
$$;

-- ------------------------------------------------------------
-- 11. RECURRENT GRADIENT PROPAGATION FUNCTION
-- ------------------------------------------------------------

CREATE OR REPLACE FUNCTION recurrent_gradient_product(
    p_recurrent_weight DOUBLE PRECISION,
    p_sequence_length INTEGER,
    p_activation_derivative DOUBLE PRECISION DEFAULT 1.0
)
RETURNS DOUBLE PRECISION
LANGUAGE plpgsql
IMMUTABLE
AS $$
DECLARE
    v_factor DOUBLE PRECISION;
    v_exponent DOUBLE PRECISION;
BEGIN
    IF
        p_recurrent_weight IS NULL
        OR p_activation_derivative IS NULL
        OR p_sequence_length IS NULL
        OR p_sequence_length < 0
        OR p_activation_derivative < 0
        OR p_activation_derivative > 1
        OR p_recurrent_weight = 'Infinity'::DOUBLE PRECISION
        OR p_recurrent_weight = '-Infinity'::DOUBLE PRECISION
        OR p_recurrent_weight = 'NaN'::DOUBLE PRECISION
    THEN
        RAISE EXCEPTION 'Invalid recurrent gradient parameters';
    END IF;

    v_factor := ABS(
        p_recurrent_weight * p_activation_derivative
    );

    IF p_sequence_length = 0 THEN
        RETURN 1.0;
    END IF;

    IF v_factor = 0 THEN
        RETURN 0.0;
    END IF;

    v_exponent :=
        p_sequence_length * LN(v_factor);

    IF v_exponent > 709 THEN
        RETURN 'Infinity'::DOUBLE PRECISION;
    END IF;

    IF v_exponent < -745 THEN
        RETURN 0.0;
    END IF;

    RETURN EXP(v_exponent);
END;
$$;

-- ------------------------------------------------------------
-- 12. EXPERIMENT ELIGIBILITY FUNCTION
-- ------------------------------------------------------------

CREATE OR REPLACE FUNCTION evaluate_experiment(
    p_experiment_id BIGINT
)
RETURNS TABLE (
    experiment_name VARCHAR,
    architecture VARCHAR,
    status training_status,
    sequence_length INTEGER,
    gradient_state gradient_condition,
    eligible BOOLEAN
)
LANGUAGE sql
STABLE
AS $$
    SELECT
        e.experiment_name::VARCHAR,
        a.architecture_name::VARCHAR,
        e.status,
        e.sequence_length,
        COALESCE(
            (
                SELECT
                    CASE
                        WHEN BOOL_OR(
                            gm.condition = 'EXPLODING'
                        )
                        THEN 'EXPLODING'::gradient_condition

                        WHEN BOOL_OR(
                            gm.condition = 'INVALID'
                        )
                        THEN 'INVALID'::gradient_condition

                        WHEN BOOL_AND(
                            gm.condition = 'VANISHING'
                        )
                        THEN 'VANISHING'::gradient_condition

                        ELSE 'STABLE'::gradient_condition
                    END
                FROM training_epochs te
                JOIN gradient_measurements gm
                    ON gm.epoch_id = te.epoch_id
                WHERE te.experiment_id = e.experiment_id
            ),
            'INVALID'::gradient_condition
        ) AS gradient_state,

        (
            e.status = 'COMPLETED'
            AND EXISTS (
                SELECT 1
                FROM training_epochs te
                JOIN gradient_measurements gm
                    ON gm.epoch_id = te.epoch_id
                WHERE te.experiment_id = e.experiment_id
            )
            AND NOT EXISTS (
                SELECT 1
                FROM training_epochs te
                JOIN gradient_measurements gm
                    ON gm.epoch_id = te.epoch_id
                WHERE te.experiment_id = e.experiment_id
                  AND gm.condition IN ('EXPLODING', 'INVALID')
            )
        ) AS eligible

    FROM experiments e
    JOIN architectures a
        ON a.architecture_id = e.architecture_id
    WHERE e.experiment_id = p_experiment_id;
$$;

-- ------------------------------------------------------------
-- 13. MEASUREMENT VALIDATION TRIGGER
-- ------------------------------------------------------------

CREATE OR REPLACE FUNCTION validate_gradient_measurement()
RETURNS TRIGGER
LANGUAGE plpgsql
AS $$
DECLARE
    v_vanishing DOUBLE PRECISION;
    v_exploding DOUBLE PRECISION;
    v_actual gradient_condition;
BEGIN
    SELECT
        e.vanishing_threshold,
        e.exploding_threshold
    INTO
        v_vanishing,
        v_exploding
    FROM training_epochs te
    JOIN experiments e
        ON e.experiment_id = te.experiment_id
    WHERE te.epoch_id = NEW.epoch_id;

    IF NOT FOUND THEN
        RAISE EXCEPTION 'Training epoch does not exist';
    END IF;

    v_actual := classify_gradient(
        NEW.gradient_norm,
        v_vanishing,
        v_exploding
    );

    IF v_actual = 'INVALID' THEN
        RAISE EXCEPTION 'Invalid gradient measurement';
    END IF;

    IF NEW.condition <> v_actual THEN
        RAISE EXCEPTION
            'Gradient classification mismatch: supplied %, expected %',
            NEW.condition,
            v_actual;
    END IF;

    RETURN NEW;
END;
$$;

CREATE TRIGGER trg_validate_gradient_measurement
BEFORE INSERT OR UPDATE
ON gradient_measurements
FOR EACH ROW
EXECUTE FUNCTION validate_gradient_measurement();

-- ------------------------------------------------------------
-- 14. TRAINING EPOCH INTEGRITY TRIGGER
-- ------------------------------------------------------------

CREATE OR REPLACE FUNCTION prevent_duplicate_epoch_conflicts()
RETURNS TRIGGER
LANGUAGE plpgsql
AS $$
DECLARE
    v_status training_status;
BEGIN
    SELECT status
    INTO v_status
    FROM experiments
    WHERE experiment_id = NEW.experiment_id
    FOR UPDATE;

    IF v_status IS DISTINCT FROM 'RUNNING' THEN
        RAISE EXCEPTION
            'Training epochs can only be recorded for running experiments';
    END IF;

    RETURN NEW;
END;
$$;

CREATE TRIGGER trg_epoch_experiment_status
BEFORE INSERT
ON training_epochs
FOR EACH ROW
EXECUTE FUNCTION prevent_duplicate_epoch_conflicts();

-- ------------------------------------------------------------
-- 15. UPDATE DECISION VALIDATION TRIGGER
-- ------------------------------------------------------------

CREATE OR REPLACE FUNCTION validate_update_decision()
RETURNS TRIGGER
LANGUAGE plpgsql
AS $$
DECLARE
    v_experiment_id BIGINT;
    v_clip_threshold DOUBLE PRECISION;
    v_vanishing_threshold DOUBLE PRECISION;
    v_exploding_threshold DOUBLE PRECISION;
BEGIN
    SELECT
        e.experiment_id,
        e.gradient_clip_threshold,
        e.vanishing_threshold,
        e.exploding_threshold
    INTO
        v_experiment_id,
        v_clip_threshold,
        v_vanishing_threshold,
        v_exploding_threshold
    FROM training_epochs te
    JOIN experiments e
        ON e.experiment_id = te.experiment_id
    WHERE te.epoch_id = NEW.epoch_id;

    IF NOT FOUND THEN
        RAISE EXCEPTION 'Unknown training epoch';
    END IF;

    IF NEW.decision = 'CLIPPED' THEN
        IF
            NEW.original_gradient_norm <= v_clip_threshold
            OR NEW.effective_gradient_norm > v_clip_threshold + 1e-10
        THEN
            RAISE EXCEPTION 'Invalid clipping decision';
        END IF;
    END IF;

    IF
        NEW.decision = 'ACCEPTED'
        AND NEW.original_gradient_norm > v_exploding_threshold
    THEN
        RAISE EXCEPTION
            'Exploding gradient cannot be accepted without clipping';
    END IF;

    IF
        NEW.decision = 'REJECTED'
        AND NEW.reason = ''
    THEN
        RAISE EXCEPTION
            'Rejected update requires a reason';
    END IF;

    RETURN NEW;
END;
$$;

CREATE TRIGGER trg_validate_update_decision
BEFORE INSERT OR UPDATE
ON update_decisions
FOR EACH ROW
EXECUTE FUNCTION validate_update_decision();

-- ------------------------------------------------------------
-- 16. SAMPLE TRAINING WORKFLOW
-- ------------------------------------------------------------

DO $$
DECLARE
    v_experiment_id BIGINT;
    v_epoch_id BIGINT;
BEGIN
    SELECT experiment_id
    INTO v_experiment_id
    FROM experiments
    WHERE experiment_name = 'RNN_Exploding_Experiment';

    INSERT INTO training_epochs (
        experiment_id,
        epoch_number,
        training_loss,
        validation_loss,
        learning_rate
    )
    VALUES (
        v_experiment_id,
        1,
        0.85,
        0.92,
        0.01
    )
    RETURNING epoch_id INTO v_epoch_id;

    INSERT INTO gradient_measurements (
        epoch_id,
        layer_index,
        layer_name,
        gradient_norm,
        mean_gradient,
        maximum_absolute_gradient,
        minimum_absolute_gradient,
        condition
    )
    VALUES
    (
        v_epoch_id,
        0,
        'Input Layer',
        0.25,
        0.02,
        0.12,
        0.001,
        'STABLE'
    ),
    (
        v_epoch_id,
        1,
        'Recurrent Layer',
        25.0,
        4.5,
        12.0,
        0.05,
        'EXPLODING'
    );

    INSERT INTO update_decisions (
        epoch_id,
        original_gradient_norm,
        effective_gradient_norm,
        decision,
        reason
    )
    VALUES (
        v_epoch_id,
        25.0,
        1.0,
        'CLIPPED',
        'Global norm clipping applied before parameter update.'
    );

    INSERT INTO interventions (
        experiment_id,
        intervention,
        threshold,
        description
    )
    VALUES (
        v_experiment_id,
        'GLOBAL_NORM_CLIPPING',
        1.0,
        'Gradient vector scaled to a maximum global norm of 1.0.'
    );

    UPDATE experiments
    SET status = 'COMPLETED'
    WHERE experiment_id = v_experiment_id;

END;
$$;

-- ------------------------------------------------------------
-- 17. VANISHING GRADIENT EXPERIMENT
-- ------------------------------------------------------------

DO $$
DECLARE
    v_experiment_id BIGINT;
    v_epoch_id BIGINT;
BEGIN
    SELECT experiment_id
    INTO v_experiment_id
    FROM experiments
    WHERE experiment_name = 'RNN_Vanishing_Experiment';

    INSERT INTO training_epochs (
        experiment_id,
        epoch_number,
        training_loss,
        validation_loss,
        learning_rate
    )
    VALUES (
        v_experiment_id,
        1,
        1.45,
        1.52,
        0.001
    )
    RETURNING epoch_id INTO v_epoch_id;

    INSERT INTO gradient_measurements (
        epoch_id,
        layer_index,
        layer_name,
        gradient_norm,
        mean_gradient,
        maximum_absolute_gradient,
        minimum_absolute_gradient,
        condition
    )
    VALUES
    (
        v_epoch_id,
        0,
        'Input Layer',
        0.0000001,
        0.00000002,
        0.00000005,
        0.000000001,
        'VANISHING'
    ),
    (
        v_epoch_id,
        1,
        'Recurrent Layer',
        0.00000001,
        0.000000001,
        0.000000005,
        0.0000000001,
        'VANISHING'
    );

    INSERT INTO update_decisions (
        epoch_id,
        original_gradient_norm,
        effective_gradient_norm,
        decision,
        reason
    )
    VALUES (
        v_epoch_id,
        0.0000001,
        0.0000001,
        'ACCEPTED',
        'Numerically valid update; vanishing gradient recorded for monitoring.'
    );

    UPDATE experiments
    SET status = 'COMPLETED'
    WHERE experiment_id = v_experiment_id;
END;
$$;

-- ------------------------------------------------------------
-- 18. VALIDATION QUERIES
-- ------------------------------------------------------------

-- Classify theoretical recurrent gradient magnitudes.
SELECT
    recurrent_weight,
    sequence_length,
    recurrent_gradient_product(
        recurrent_weight,
        sequence_length,
        1.0
    ) AS gradient_magnitude,
    classify_gradient(
        recurrent_gradient_product(
            recurrent_weight,
            sequence_length,
            1.0
        ),
        0.00001,
        10.0
    ) AS gradient_state
FROM (
    VALUES
        (0.5::DOUBLE PRECISION, 5),
        (0.5::DOUBLE PRECISION, 20),
        (0.9::DOUBLE PRECISION, 50),
        (1.0::DOUBLE PRECISION, 50),
        (1.5::DOUBLE PRECISION, 20)
) AS scenarios(recurrent_weight, sequence_length);

-- ------------------------------------------------------------
-- 19. RETRIEVAL: EXPERIMENT AND ARCHITECTURE
-- ------------------------------------------------------------

SELECT
    e.experiment_name,
    a.architecture_name,
    e.sequence_length,
    e.hidden_dimension,
    e.learning_rate,
    e.recurrent_weight,
    e.intervention,
    e.status
FROM experiments e
JOIN architectures a
    ON a.architecture_id = e.architecture_id
ORDER BY e.experiment_name;

-- ------------------------------------------------------------
-- 20. AGGREGATION: GRADIENT CONDITION DISTRIBUTION
-- ------------------------------------------------------------

SELECT
    e.experiment_name,
    gm.condition,
    COUNT(*) AS measurement_count,
    AVG(gm.gradient_norm) AS average_gradient_norm,
    MAX(gm.gradient_norm) AS maximum_gradient_norm,
    MIN(gm.gradient_norm) AS minimum_gradient_norm
FROM experiments e
JOIN training_epochs te
    ON te.experiment_id = e.experiment_id
JOIN gradient_measurements gm
    ON gm.epoch_id = te.epoch_id
GROUP BY
    e.experiment_name,
    gm.condition
ORDER BY
    e.experiment_name,
    gm.condition;

-- ------------------------------------------------------------
-- 21. LAYER-WISE GRADIENT EVALUATION
-- ------------------------------------------------------------

SELECT
    e.experiment_name,
    gm.layer_name,
    gm.layer_index,
    gm.gradient_norm,
    gm.condition,
    CASE
        WHEN gm.condition = 'VANISHING'
            THEN 'Weak learning signal'
        WHEN gm.condition = 'EXPLODING'
            THEN 'Potential unstable parameter update'
        WHEN gm.condition = 'INVALID'
            THEN 'Reject numerical result'
        ELSE 'Within configured thresholds'
    END AS interpretation
FROM gradient_measurements gm
JOIN training_epochs te
    ON te.epoch_id = gm.epoch_id
JOIN experiments e
    ON e.experiment_id = te.experiment_id
ORDER BY
    e.experiment_name,
    gm.layer_index;

-- ------------------------------------------------------------
-- 22. APPROVAL AND ELIGIBILITY REPORT
-- ------------------------------------------------------------

SELECT *
FROM evaluate_experiment(
    (
        SELECT experiment_id
        FROM experiments
        WHERE experiment_name = 'RNN_Exploding_Experiment'
    )
);

-- ------------------------------------------------------------
-- 23. EXPERIMENT COMPARISON
-- ------------------------------------------------------------

WITH experiment_metrics AS (
    SELECT
        e.experiment_id,
        e.experiment_name,
        a.architecture_name,
        e.sequence_length,
        AVG(te.training_loss) AS average_training_loss,
        AVG(te.validation_loss) AS average_validation_loss,
        AVG(gm.gradient_norm) AS average_gradient_norm,
        COUNT(DISTINCT te.epoch_id) AS recorded_epochs,
        COUNT(*) FILTER (
            WHERE gm.condition = 'VANISHING'
        ) AS vanishing_measurements,
        COUNT(*) FILTER (
            WHERE gm.condition = 'EXPLODING'
        ) AS exploding_measurements
    FROM experiments e
    JOIN architectures a
        ON a.architecture_id = e.architecture_id
    LEFT JOIN training_epochs te
        ON te.experiment_id = e.experiment_id
    LEFT JOIN gradient_measurements gm
        ON gm.epoch_id = te.epoch_id
    GROUP BY
        e.experiment_id,
        e.experiment_name,
        a.architecture_name,
        e.sequence_length
)
SELECT *
FROM experiment_metrics
ORDER BY
    exploding_measurements DESC,
    vanishing_measurements DESC;

-- ------------------------------------------------------------
-- 24. UPDATE INTERVENTION REPORT
-- ------------------------------------------------------------

SELECT
    e.experiment_name,
    i.intervention,
    i.threshold,
    i.description,
    i.applied_at
FROM interventions i
JOIN experiments e
    ON e.experiment_id = i.experiment_id
ORDER BY
    i.applied_at DESC;

-- ------------------------------------------------------------
-- 25. TRANSACTIONAL FAILURE DEMONSTRATION
-- ------------------------------------------------------------

-- A deliberately invalid gradient measurement.
-- The exception is caught by a PL/pgSQL subtransaction.
-- No invalid record is committed.

DO $$
DECLARE
    v_epoch_id BIGINT;
BEGIN
    SELECT te.epoch_id
    INTO v_epoch_id
    FROM training_epochs te
    JOIN experiments e
        ON e.experiment_id = te.experiment_id
    WHERE e.experiment_name = 'RNN_Vanishing_Experiment'
      AND te.epoch_number = 1;

    BEGIN
        INSERT INTO gradient_measurements (
            epoch_id,
            layer_index,
            layer_name,
            gradient_norm,
            mean_gradient,
            maximum_absolute_gradient,
            minimum_absolute_gradient,
            condition
        )
        VALUES (
            v_epoch_id,
            5,
            'Invalid Diagnostic',
            1000,
            100,
            500,
            1,
            'STABLE'
        );

    EXCEPTION
        WHEN OTHERS THEN
            RAISE NOTICE
                'Invalid measurement rejected: %',
                SQLERRM;
    END;
END;
$$;

-- ------------------------------------------------------------
-- 26. FINAL TRAINING DASHBOARD VIEW
-- ------------------------------------------------------------

CREATE OR REPLACE VIEW experiment_dashboard AS
SELECT
    e.experiment_id,
    e.experiment_name,
    a.architecture_name,
    e.sequence_length,
    e.hidden_dimension,
    e.learning_rate,
    e.intervention,
    e.status,

    COUNT(DISTINCT te.epoch_id) AS total_epochs,

    ROUND(
        AVG(te.training_loss)::NUMERIC,
        6
    ) AS average_training_loss,

    ROUND(
        AVG(te.validation_loss)::NUMERIC,
        6
    ) AS average_validation_loss,

    ROUND(
        AVG(gm.gradient_norm)::NUMERIC,
        8
    ) AS average_gradient_norm,

    COUNT(*) FILTER (
        WHERE gm.condition = 'VANISHING'
    ) AS vanishing_count,

    COUNT(*) FILTER (
        WHERE gm.condition = 'EXPLODING'
    ) AS exploding_count

FROM experiments e
JOIN architectures a
    ON a.architecture_id = e.architecture_id
LEFT JOIN training_epochs te
    ON te.experiment_id = e.experiment_id
LEFT JOIN gradient_measurements gm
    ON gm.epoch_id = te.epoch_id

GROUP BY
    e.experiment_id,
    e.experiment_name,
    a.architecture_name,
    e.sequence_length,
    e.hidden_dimension,
    e.learning_rate,
    e.intervention,
    e.status;

SELECT *
FROM experiment_dashboard
ORDER BY experiment_name;

COMMIT;
