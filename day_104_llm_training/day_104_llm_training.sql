/*
===============================================================================
LLM PRETRAINING COMPUTE ESTIMATOR
PostgreSQL 14+

Features:
1. Model and dataset configuration management.
2. Dataset token and sequence calculations.
3. Next-token prediction target estimation.
4. Optimization step calculation.
5. Training FLOPs estimation.
6. GPU execution time estimation.
7. Persistent training estimate history.
===============================================================================
*/

CREATE SCHEMA IF NOT EXISTS llm_training;

SET search_path TO llm_training, public;


/* ============================================================================
   1. MODEL AND DATASET CONFIGURATION
============================================================================ */

CREATE TABLE IF NOT EXISTS training_configurations (
    configuration_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    model_name VARCHAR(150) NOT NULL,

    dataset_name VARCHAR(200) NOT NULL,

    dataset_tokens BIGINT NOT NULL
        CHECK (dataset_tokens > 0),

    model_parameters BIGINT NOT NULL
        CHECK (model_parameters > 0),

    sequence_length BIGINT NOT NULL
        CHECK (sequence_length > 0),

    batch_sequences BIGINT NOT NULL
        CHECK (batch_sequences > 0),

    epochs BIGINT NOT NULL DEFAULT 1
        CHECK (epochs > 0),

    peak_gpu_tflops NUMERIC(18, 4) NOT NULL
        CHECK (peak_gpu_tflops > 0),

    utilization NUMERIC(8, 6) NOT NULL
        CHECK (utilization > 0 AND utilization <= 1),

    gpu_count BIGINT NOT NULL
        CHECK (gpu_count > 0),

    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,

    CHECK (dataset_tokens >= sequence_length),

    CHECK (length(trim(model_name)) > 0),

    CHECK (length(trim(dataset_name)) > 0)
);


/* ============================================================================
   2. TRAINING ESTIMATE HISTORY
============================================================================ */

CREATE TABLE IF NOT EXISTS training_estimates (
    estimate_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    configuration_id BIGINT NOT NULL
        REFERENCES training_configurations(configuration_id)
        ON DELETE RESTRICT,

    training_tokens NUMERIC(30, 0) NOT NULL,

    sequences_per_epoch NUMERIC(30, 0) NOT NULL,

    total_sequences NUMERIC(30, 0) NOT NULL,

    next_token_targets NUMERIC(30, 0) NOT NULL,

    optimization_steps NUMERIC(30, 0) NOT NULL,

    estimated_flops NUMERIC(45, 4) NOT NULL,

    wall_clock_seconds NUMERIC(35, 6) NOT NULL,

    wall_clock_hours NUMERIC(35, 6) NOT NULL,

    total_gpu_hours NUMERIC(35, 6) NOT NULL,

    calculated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,

    CHECK (training_tokens > 0),

    CHECK (sequences_per_epoch > 0),

    CHECK (total_sequences > 0),

    CHECK (next_token_targets >= 0),

    CHECK (optimization_steps > 0),

    CHECK (estimated_flops > 0),

    CHECK (wall_clock_seconds > 0),

    CHECK (wall_clock_hours > 0),

    CHECK (total_gpu_hours > 0)
);


/* ============================================================================
   3. PRETRAINING ESTIMATION FUNCTION
============================================================================ */

CREATE OR REPLACE FUNCTION estimate_pretraining(
    p_dataset_tokens BIGINT,
    p_model_parameters BIGINT,
    p_sequence_length BIGINT,
    p_batch_sequences BIGINT,
    p_epochs BIGINT,
    p_peak_gpu_tflops NUMERIC,
    p_utilization NUMERIC,
    p_gpu_count BIGINT
)
RETURNS TABLE (
    training_tokens NUMERIC,
    sequences_per_epoch NUMERIC,
    total_sequences NUMERIC,
    next_token_targets NUMERIC,
    optimization_steps NUMERIC,
    estimated_flops NUMERIC,
    wall_clock_seconds NUMERIC,
    wall_clock_hours NUMERIC,
    total_gpu_hours NUMERIC
)
LANGUAGE plpgsql
IMMUTABLE
AS $function$
DECLARE
    v_sequences NUMERIC;
    v_total_sequences NUMERIC;
    v_training_tokens NUMERIC;
    v_targets NUMERIC;
    v_steps NUMERIC;
    v_flops NUMERIC;
    v_cluster_flops NUMERIC;
    v_seconds NUMERIC;
    v_hours NUMERIC;
    v_gpu_hours NUMERIC;
BEGIN

    /* Input validation */

    IF p_dataset_tokens IS NULL
       OR p_model_parameters IS NULL
       OR p_sequence_length IS NULL
       OR p_batch_sequences IS NULL
       OR p_epochs IS NULL
       OR p_peak_gpu_tflops IS NULL
       OR p_utilization IS NULL
       OR p_gpu_count IS NULL
    THEN
        RAISE EXCEPTION 'All configuration parameters are required.';
    END IF;

    IF p_dataset_tokens <= 0
       OR p_model_parameters <= 0
       OR p_sequence_length <= 0
       OR p_batch_sequences <= 0
       OR p_epochs <= 0
       OR p_gpu_count <= 0
    THEN
        RAISE EXCEPTION 'Integer parameters must be positive.';
    END IF;

    IF p_dataset_tokens < p_sequence_length THEN
        RAISE EXCEPTION
            'Dataset must contain at least one complete sequence.';
    END IF;

    IF p_peak_gpu_tflops <= 0 THEN
        RAISE EXCEPTION 'GPU TFLOPS must be positive.';
    END IF;

    IF p_utilization <= 0 OR p_utilization > 1 THEN
        RAISE EXCEPTION
            'GPU utilization must be between 0 and 1.';
    END IF;

    /* Calculate sequence count. */

    v_sequences := CEIL(
        p_dataset_tokens::NUMERIC /
        p_sequence_length::NUMERIC
    );

    v_total_sequences := v_sequences * p_epochs;

    /* Calculate total training tokens. */

    v_training_tokens :=
        p_dataset_tokens::NUMERIC * p_epochs;

    /*
       Each independent sequence has one fewer next-token
       target than input tokens.
    */

    v_targets := (
        p_dataset_tokens::NUMERIC - v_sequences
    ) * p_epochs;

    /* Calculate optimizer steps. */

    v_steps := CEIL(
        v_total_sequences /
        p_batch_sequences::NUMERIC
    );

    /*
       Approximate dense-transformer training FLOPs:

       FLOPs = 6 * model_parameters * training_tokens
    */

    v_flops :=
        6::NUMERIC *
        p_model_parameters::NUMERIC *
        v_training_tokens;

    /* Effective GPU cluster throughput. */

    v_cluster_flops :=
        p_peak_gpu_tflops *
        1000000000000::NUMERIC *
        p_utilization *
        p_gpu_count::NUMERIC;

    /* Estimate elapsed training time. */

    v_seconds := v_flops / v_cluster_flops;

    v_hours := v_seconds / 3600::NUMERIC;

    v_gpu_hours := v_hours * p_gpu_count::NUMERIC;

    RETURN QUERY
    SELECT
        v_training_tokens,
        v_sequences,
        v_total_sequences,
        v_targets,
        v_steps,
        v_flops,
        v_seconds,
        v_hours,
        v_gpu_hours;

END;
$function$;


/* ============================================================================
   4. PERSISTENT ESTIMATION PROCEDURE
============================================================================ */

CREATE OR REPLACE PROCEDURE save_pretraining_estimate(
    p_configuration_id BIGINT
)
LANGUAGE plpgsql
AS $procedure$
DECLARE
    v_config training_configurations%ROWTYPE;
BEGIN

    SELECT *
    INTO STRICT v_config
    FROM training_configurations
    WHERE configuration_id = p_configuration_id;

    INSERT INTO training_estimates (
        configuration_id,
        training_tokens,
        sequences_per_epoch,
        total_sequences,
        next_token_targets,
        optimization_steps,
        estimated_flops,
        wall_clock_seconds,
        wall_clock_hours,
        total_gpu_hours
    )
    SELECT
        p_configuration_id,
        result.training_tokens,
        result.sequences_per_epoch,
        result.total_sequences,
        result.next_token_targets,
        result.optimization_steps,
        result.estimated_flops,
        result.wall_clock_seconds,
        result.wall_clock_hours,
        result.total_gpu_hours
    FROM estimate_pretraining(
        v_config.dataset_tokens,
        v_config.model_parameters,
        v_config.sequence_length,
        v_config.batch_sequences,
        v_config.epochs,
        v_config.peak_gpu_tflops,
        v_config.utilization,
        v_config.gpu_count
    ) AS result;

END;
$procedure$;


/* ============================================================================
   5. INDEXES
============================================================================ */

CREATE INDEX IF NOT EXISTS idx_training_estimates_configuration
ON training_estimates(configuration_id);

CREATE INDEX IF NOT EXISTS idx_training_estimates_calculated
ON training_estimates(calculated_at DESC);


/* ============================================================================
   6. SAMPLE CONFIGURATION
============================================================================ */

INSERT INTO training_configurations (
    model_name,
    dataset_name,
    dataset_tokens,
    model_parameters,
    sequence_length,
    batch_sequences,
    epochs,
    peak_gpu_tflops,
    utilization,
    gpu_count
)
VALUES (
    'Example-7B',
    'Example-Pretraining-Corpus',
    1000000000,
    7000000000,
    2048,
    512,
    1,
    312.0,
    0.45,
    8
);


/* ============================================================================
   7. RUN ESTIMATION WITHOUT SAVING
============================================================================ */

SELECT *
FROM estimate_pretraining(
    1000000000,
    7000000000,
    2048,
    512,
    1,
    312.0,
    0.45,
    8
);


/* ============================================================================
   8. SAVE THE ESTIMATE
============================================================================ */

CALL save_pretraining_estimate(1);


/* ============================================================================
   9. VIEW HISTORICAL ESTIMATES
============================================================================ */

SELECT
    c.model_name,
    c.dataset_name,
    e.training_tokens,
    e.next_token_targets,
    e.optimization_steps,
    e.estimated_flops,
    e.wall_clock_hours,
    e.total_gpu_hours,
    e.calculated_at
FROM training_estimates e
JOIN training_configurations c
    ON c.configuration_id = e.configuration_id
ORDER BY e.calculated_at DESC;


/* ============================================================================
   10. COMPARE CONFIGURATIONS
============================================================================ */

SELECT
    model_name,
    dataset_name,
    model_parameters,
    dataset_tokens,
    sequence_length,
    gpu_count,
    peak_gpu_tflops,
    utilization
FROM training_configurations
ORDER BY model_parameters DESC;
