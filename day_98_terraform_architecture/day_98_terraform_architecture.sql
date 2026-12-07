-- ============================================================
-- TRANSFORMER ARCHITECTURE DATABASE
-- PostgreSQL 15+
--
-- Domain:
--   Model configurations
--   Encoder and decoder layers
--   Multi-head attention
--   Residual connections
--   Layer normalization
--   Feed-forward networks
--   Architecture validation
--   Inference execution
--   Experiment metrics and checkpoints
--
-- This database manages architecture definitions and execution
-- metadata. Numerical tensor operations are performed by the
-- application runtime.
-- ============================================================

BEGIN;

CREATE SCHEMA IF NOT EXISTS transformer_lab;

SET search_path TO transformer_lab, public;

-- ============================================================
-- 1. DOMAIN TYPES
-- ============================================================

CREATE TYPE architecture_type AS ENUM (
    'ENCODER_ONLY',
    'DECODER_ONLY',
    'ENCODER_DECODER'
);

CREATE TYPE component_type AS ENUM (
    'TOKEN_EMBEDDING',
    'POSITIONAL_ENCODING',
    'MULTI_HEAD_ATTENTION',
    'CAUSAL_SELF_ATTENTION',
    'CROSS_ATTENTION',
    'RESIDUAL_CONNECTION',
    'LAYER_NORMALIZATION',
    'FEED_FORWARD',
    'OUTPUT_PROJECTION'
);

CREATE TYPE layer_category AS ENUM (
    'ENCODER',
    'DECODER',
    'EMBEDDING',
    'OUTPUT'
);

CREATE TYPE experiment_status AS ENUM (
    'CREATED',
    'VALIDATING',
    'READY',
    'RUNNING',
    'COMPLETED',
    'FAILED',
    'CANCELLED'
);

CREATE TYPE validation_status AS ENUM (
    'PASSED',
    'FAILED',
    'WARNING'
);

CREATE TYPE execution_type AS ENUM (
    'TRAINING',
    'INFERENCE',
    'EVALUATION'
);

CREATE TYPE checkpoint_status AS ENUM (
    'AVAILABLE',
    'ARCHIVED',
    'INVALID'
);

-- ============================================================
-- 2. MODEL CONFIGURATIONS
-- ============================================================

CREATE TABLE model_configurations (
    configuration_id BIGINT GENERATED ALWAYS AS IDENTITY
        PRIMARY KEY,

    model_name VARCHAR(150) NOT NULL,

    architecture architecture_type NOT NULL,

    vocabulary_size INTEGER NOT NULL
        CHECK (vocabulary_size >= 2),

    d_model INTEGER NOT NULL
        CHECK (d_model > 0),

    number_of_heads INTEGER NOT NULL
        CHECK (number_of_heads > 0),

    d_ff INTEGER NOT NULL
        CHECK (d_ff >= d_model),

    encoder_layers INTEGER NOT NULL DEFAULT 0
        CHECK (encoder_layers >= 0),

    decoder_layers INTEGER NOT NULL DEFAULT 0
        CHECK (decoder_layers >= 0),

    maximum_sequence_length INTEGER NOT NULL
        CHECK (maximum_sequence_length > 0),

    normalization_epsilon DOUBLE PRECISION NOT NULL
        DEFAULT 0.00001
        CHECK (normalization_epsilon > 0),

    dropout_rate DOUBLE PRECISION NOT NULL DEFAULT 0.0
        CHECK (dropout_rate >= 0 AND dropout_rate < 1),

    random_seed BIGINT NOT NULL DEFAULT 42,

    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,

    CONSTRAINT valid_attention_dimensions
        CHECK (d_model % number_of_heads = 0),

    CONSTRAINT valid_architecture_layers
        CHECK (
            (
                architecture = 'ENCODER_ONLY'
                AND encoder_layers > 0
                AND decoder_layers = 0
            )
            OR
            (
                architecture = 'DECODER_ONLY'
                AND decoder_layers > 0
                AND encoder_layers = 0
            )
            OR
            (
                architecture = 'ENCODER_DECODER'
                AND encoder_layers > 0
                AND decoder_layers > 0
            )
        )
);

-- ============================================================
-- 3. ARCHITECTURE LAYERS
-- ============================================================

CREATE TABLE architecture_layers (
    layer_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    configuration_id BIGINT NOT NULL
        REFERENCES model_configurations(configuration_id)
        ON DELETE CASCADE,

    layer_name VARCHAR(150) NOT NULL,

    layer_type layer_category NOT NULL,

    layer_index INTEGER NOT NULL
        CHECK (layer_index >= 0),

    input_dimension INTEGER NOT NULL
        CHECK (input_dimension > 0),

    output_dimension INTEGER NOT NULL
        CHECK (output_dimension > 0),

    enabled BOOLEAN NOT NULL DEFAULT TRUE,

    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,

    UNIQUE (configuration_id, layer_type, layer_index)
);

CREATE INDEX idx_architecture_layers_configuration
    ON architecture_layers(configuration_id, layer_type, layer_index);

-- ============================================================
-- 4. COMPONENT DEFINITIONS
-- ============================================================

CREATE TABLE architecture_components (
    component_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    layer_id BIGINT NOT NULL
        REFERENCES architecture_layers(layer_id)
        ON DELETE CASCADE,

    component component_type NOT NULL,

    component_order INTEGER NOT NULL
        CHECK (component_order >= 0),

    input_dimension INTEGER NOT NULL
        CHECK (input_dimension > 0),

    output_dimension INTEGER NOT NULL
        CHECK (output_dimension > 0),

    residual_enabled BOOLEAN NOT NULL DEFAULT FALSE,

    normalization_enabled BOOLEAN NOT NULL DEFAULT FALSE,

    activation_function VARCHAR(40),

    parameters JSONB NOT NULL DEFAULT '{}'::jsonb,

    UNIQUE (layer_id, component_order),

    CHECK (jsonb_typeof(parameters) = 'object')
);

CREATE INDEX idx_components_layer
    ON architecture_components(layer_id, component_order);

CREATE INDEX idx_components_type
    ON architecture_components(component);

CREATE INDEX idx_components_parameters
    ON architecture_components USING GIN(parameters);

-- ============================================================
-- 5. EXPERIMENTS
-- ============================================================

CREATE TABLE experiments (
    experiment_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    configuration_id BIGINT NOT NULL
        REFERENCES model_configurations(configuration_id),

    experiment_name VARCHAR(180) NOT NULL,

    status experiment_status NOT NULL DEFAULT 'CREATED',

    execution_mode execution_type NOT NULL,

    dataset_name VARCHAR(180),

    dataset_version VARCHAR(80),

    requested_by VARCHAR(120) NOT NULL,

    started_at TIMESTAMPTZ,

    completed_at TIMESTAMPTZ,

    failure_reason TEXT,

    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,

    CHECK (
        completed_at IS NULL
        OR started_at IS NULL
        OR completed_at >= started_at
    ),

    CHECK (
        (status = 'FAILED' AND failure_reason IS NOT NULL)
        OR
        (status <> 'FAILED')
    )
);

CREATE INDEX idx_experiments_status
    ON experiments(status, created_at DESC);

CREATE INDEX idx_experiments_configuration
    ON experiments(configuration_id, created_at DESC);

-- ============================================================
-- 6. ARCHITECTURE VALIDATION RESULTS
-- ============================================================

CREATE TABLE architecture_validations (
    validation_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    configuration_id BIGINT NOT NULL
        REFERENCES model_configurations(configuration_id)
        ON DELETE CASCADE,

    experiment_id BIGINT
        REFERENCES experiments(experiment_id)
        ON DELETE CASCADE,

    validation_rule VARCHAR(150) NOT NULL,

    result validation_status NOT NULL,

    details TEXT NOT NULL,

    validated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX idx_validations_configuration
    ON architecture_validations(configuration_id, result);

-- ============================================================
-- 7. ATTENTION CONFIGURATIONS
-- ============================================================

CREATE TABLE attention_configurations (
    attention_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    layer_id BIGINT NOT NULL
        REFERENCES architecture_layers(layer_id)
        ON DELETE CASCADE,

    attention_mode component_type NOT NULL
        CHECK (
            attention_mode IN (
                'MULTI_HEAD_ATTENTION',
                'CAUSAL_SELF_ATTENTION',
                'CROSS_ATTENTION'
            )
        ),

    number_of_heads INTEGER NOT NULL
        CHECK (number_of_heads > 0),

    head_dimension INTEGER NOT NULL
        CHECK (head_dimension > 0),

    uses_causal_mask BOOLEAN NOT NULL DEFAULT FALSE,

    uses_padding_mask BOOLEAN NOT NULL DEFAULT FALSE,

    attention_dropout DOUBLE PRECISION NOT NULL DEFAULT 0.0
        CHECK (
            attention_dropout >= 0
            AND attention_dropout < 1
        ),

    CHECK (
        (
            attention_mode = 'CAUSAL_SELF_ATTENTION'
            AND uses_causal_mask = TRUE
        )
        OR
        (
            attention_mode <> 'CAUSAL_SELF_ATTENTION'
            AND uses_causal_mask = FALSE
        )
    )
);

CREATE INDEX idx_attention_layer
    ON attention_configurations(layer_id);

-- ============================================================
-- 8. RESIDUAL CONNECTIONS
-- ============================================================

CREATE TABLE residual_connections (
    residual_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    layer_id BIGINT NOT NULL
        REFERENCES architecture_layers(layer_id)
        ON DELETE CASCADE,

    source_component_id BIGINT NOT NULL
        REFERENCES architecture_components(component_id),

    target_component_id BIGINT NOT NULL
        REFERENCES architecture_components(component_id),

    dimension INTEGER NOT NULL
        CHECK (dimension > 0),

    UNIQUE (layer_id, source_component_id, target_component_id),

    CHECK (source_component_id <> target_component_id)
);

CREATE INDEX idx_residual_layer
    ON residual_connections(layer_id);

-- ============================================================
-- 9. LAYER NORMALIZATION CONFIGURATIONS
-- ============================================================

CREATE TABLE normalization_configurations (
    normalization_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    layer_id BIGINT NOT NULL
        REFERENCES architecture_layers(layer_id)
        ON DELETE CASCADE,

    component_id BIGINT
        REFERENCES architecture_components(component_id)
        ON DELETE CASCADE,

    normalization_name VARCHAR(100) NOT NULL,

    normalized_dimension INTEGER NOT NULL
        CHECK (normalized_dimension > 0),

    epsilon DOUBLE PRECISION NOT NULL
        CHECK (epsilon > 0),

    learnable_scale BOOLEAN NOT NULL DEFAULT TRUE,

    learnable_bias BOOLEAN NOT NULL DEFAULT TRUE,

    placement VARCHAR(30) NOT NULL
        CHECK (placement IN ('PRE_NORM', 'POST_NORM')),

    UNIQUE (layer_id, normalization_name)
);

CREATE INDEX idx_normalization_layer
    ON normalization_configurations(layer_id);

-- ============================================================
-- 10. FEED-FORWARD CONFIGURATIONS
-- ============================================================

CREATE TABLE feed_forward_configurations (
    feed_forward_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    layer_id BIGINT NOT NULL
        REFERENCES architecture_layers(layer_id)
        ON DELETE CASCADE,

    input_dimension INTEGER NOT NULL
        CHECK (input_dimension > 0),

    hidden_dimension INTEGER NOT NULL
        CHECK (hidden_dimension >= input_dimension),

    output_dimension INTEGER NOT NULL
        CHECK (output_dimension > 0),

    activation_function VARCHAR(30) NOT NULL
        CHECK (
            activation_function IN (
                'RELU',
                'GELU',
                'SILU'
            )
        ),

    UNIQUE (layer_id)
);

-- ============================================================
-- 11. INFERENCE AND TRAINING EXECUTIONS
-- ============================================================

CREATE TABLE execution_runs (
    run_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    experiment_id BIGINT NOT NULL
        REFERENCES experiments(experiment_id)
        ON DELETE CASCADE,

    execution_number INTEGER NOT NULL
        CHECK (execution_number > 0),

    status experiment_status NOT NULL DEFAULT 'CREATED',

    input_sequence_length INTEGER NOT NULL
        CHECK (input_sequence_length > 0),

    target_sequence_length INTEGER
        CHECK (
            target_sequence_length IS NULL
            OR target_sequence_length > 0
        ),

    batch_size INTEGER NOT NULL DEFAULT 1
        CHECK (batch_size > 0),

    execution_duration_ms DOUBLE PRECISION
        CHECK (
            execution_duration_ms IS NULL
            OR execution_duration_ms >= 0
        ),

    memory_usage_mb DOUBLE PRECISION
        CHECK (
            memory_usage_mb IS NULL
            OR memory_usage_mb >= 0
        ),

    started_at TIMESTAMPTZ,

    completed_at TIMESTAMPTZ,

    error_message TEXT,

    UNIQUE (experiment_id, execution_number),

    CHECK (
        completed_at IS NULL
        OR started_at IS NULL
        OR completed_at >= started_at
    )
);

CREATE INDEX idx_execution_runs_experiment
    ON execution_runs(experiment_id, status);

-- ============================================================
-- 12. EXECUTION METRICS
-- ============================================================

CREATE TABLE execution_metrics (
    metric_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    run_id BIGINT NOT NULL
        REFERENCES execution_runs(run_id)
        ON DELETE CASCADE,

    metric_name VARCHAR(100) NOT NULL,

    metric_value DOUBLE PRECISION NOT NULL,

    metric_unit VARCHAR(40),

    recorded_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,

    UNIQUE (run_id, metric_name),

    CHECK (
        metric_value NOT IN (
            'NaN'::DOUBLE PRECISION,
            'Infinity'::DOUBLE PRECISION,
            '-Infinity'::DOUBLE PRECISION
        )
    )
);

CREATE INDEX idx_execution_metrics_run
    ON execution_metrics(run_id, metric_name);

-- ============================================================
-- 13. CHECKPOINT MANAGEMENT
-- ============================================================

CREATE TABLE model_checkpoints (
    checkpoint_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    configuration_id BIGINT NOT NULL
        REFERENCES model_configurations(configuration_id),

    experiment_id BIGINT
        REFERENCES experiments(experiment_id),

    checkpoint_name VARCHAR(150) NOT NULL,

    checkpoint_version INTEGER NOT NULL
        CHECK (checkpoint_version > 0),

    storage_uri TEXT NOT NULL,

    content_hash VARCHAR(128) NOT NULL,

    status checkpoint_status NOT NULL DEFAULT 'AVAILABLE',

    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,

    UNIQUE (configuration_id, checkpoint_name, checkpoint_version)
);

CREATE INDEX idx_checkpoints_configuration
    ON model_checkpoints(configuration_id, status);

-- ============================================================
-- 14. AUTOMATIC CONFIGURATION VALIDATION
-- ============================================================

CREATE OR REPLACE FUNCTION validate_model_configuration()
RETURNS TRIGGER
LANGUAGE plpgsql
AS $$
BEGIN
    IF NEW.d_model % NEW.number_of_heads <> 0 THEN
        RAISE EXCEPTION
            'd_model (%) must be divisible by number_of_heads (%)',
            NEW.d_model,
            NEW.number_of_heads;
    END IF;

    IF NEW.d_ff < NEW.d_model THEN
        RAISE EXCEPTION
            'Feed-forward dimension must be at least d_model';
    END IF;

    RETURN NEW;
END;
$$;

CREATE TRIGGER trg_validate_model_configuration
BEFORE INSERT OR UPDATE
ON model_configurations
FOR EACH ROW
EXECUTE FUNCTION validate_model_configuration();

-- ============================================================
-- 15. COMPONENT DIMENSION VALIDATION
-- ============================================================

CREATE OR REPLACE FUNCTION validate_residual_dimensions()
RETURNS TRIGGER
LANGUAGE plpgsql
AS $$
DECLARE
    source_dimension INTEGER;
    target_dimension INTEGER;
    source_layer BIGINT;
    target_layer BIGINT;
BEGIN
    SELECT output_dimension, layer_id
    INTO source_dimension, source_layer
    FROM architecture_components
    WHERE component_id = NEW.source_component_id;

    SELECT output_dimension, layer_id
    INTO target_dimension, target_layer
    FROM architecture_components
    WHERE component_id = NEW.target_component_id;

    IF source_dimension IS NULL OR target_dimension IS NULL THEN
        RAISE EXCEPTION 'Residual component does not exist';
    END IF;

    IF source_layer <> NEW.layer_id
       OR target_layer <> NEW.layer_id THEN
        RAISE EXCEPTION
            'Residual components must belong to the specified layer';
    END IF;

    IF source_dimension <> target_dimension
       OR source_dimension <> NEW.dimension THEN
        RAISE EXCEPTION
            'Residual connection dimensions must match';
    END IF;

    RETURN NEW;
END;
$$;

CREATE TRIGGER trg_validate_residual_dimensions
BEFORE INSERT OR UPDATE
ON residual_connections
FOR EACH ROW
EXECUTE FUNCTION validate_residual_dimensions();

-- ============================================================
-- 16. LAYER NORMALIZATION DIMENSION VALIDATION
-- ============================================================

CREATE OR REPLACE FUNCTION validate_normalization_dimensions()
RETURNS TRIGGER
LANGUAGE plpgsql
AS $$
DECLARE
    layer_dimension INTEGER;
BEGIN
    SELECT output_dimension
    INTO layer_dimension
    FROM architecture_layers
    WHERE layer_id = NEW.layer_id;

    IF layer_dimension IS NULL THEN
        RAISE EXCEPTION 'Layer does not exist';
    END IF;

    IF NEW.normalized_dimension <> layer_dimension THEN
        RAISE EXCEPTION
            'Normalization dimension must equal layer output dimension';
    END IF;

    IF NEW.component_id IS NOT NULL THEN
        IF NOT EXISTS (
            SELECT 1
            FROM architecture_components
            WHERE component_id = NEW.component_id
              AND layer_id = NEW.layer_id
              AND component = 'LAYER_NORMALIZATION'
        ) THEN
            RAISE EXCEPTION
                'Normalization component must belong to the same layer';
        END IF;
    END IF;

    RETURN NEW;
END;
$$;

CREATE TRIGGER trg_validate_normalization_dimensions
BEFORE INSERT OR UPDATE
ON normalization_configurations
FOR EACH ROW
EXECUTE FUNCTION validate_normalization_dimensions();

-- ============================================================
-- 17. EXPERIMENT STATE TRANSITION ENFORCEMENT
-- ============================================================

CREATE OR REPLACE FUNCTION enforce_experiment_transition()
RETURNS TRIGGER
LANGUAGE plpgsql
AS $$
BEGIN
    IF NEW.status = OLD.status THEN
        RETURN NEW;
    END IF;

    IF NOT (
        (OLD.status = 'CREATED'
            AND NEW.status IN ('VALIDATING', 'CANCELLED'))
        OR
        (OLD.status = 'VALIDATING'
            AND NEW.status IN ('READY', 'FAILED', 'CANCELLED'))
        OR
        (OLD.status = 'READY'
            AND NEW.status IN ('RUNNING', 'CANCELLED'))
        OR
        (OLD.status = 'RUNNING'
            AND NEW.status IN ('COMPLETED', 'FAILED', 'CANCELLED'))
        OR
        (OLD.status = 'FAILED'
            AND NEW.status = 'VALIDATING')
    ) THEN
        RAISE EXCEPTION
            'Invalid experiment transition: % -> %',
            OLD.status,
            NEW.status;
    END IF;

    IF NEW.status = 'FAILED'
       AND COALESCE(NEW.failure_reason, '') = '' THEN
        RAISE EXCEPTION
            'Failed experiments require a failure reason';
    END IF;

    RETURN NEW;
END;
$$;

CREATE TRIGGER trg_experiment_state_transition
BEFORE UPDATE OF status
ON experiments
FOR EACH ROW
EXECUTE FUNCTION enforce_experiment_transition();

-- ============================================================
-- 18. CONFIGURATION VALIDATION PROCEDURE
-- ============================================================

CREATE OR REPLACE PROCEDURE validate_architecture(
    IN p_configuration_id BIGINT
)
LANGUAGE plpgsql
AS $$
DECLARE
    config RECORD;
    actual_encoder_layers INTEGER;
    actual_decoder_layers INTEGER;
BEGIN
    SELECT *
    INTO config
    FROM model_configurations
    WHERE configuration_id = p_configuration_id;

    IF NOT FOUND THEN
        RAISE EXCEPTION 'Configuration % does not exist',
            p_configuration_id;
    END IF;

    DELETE FROM architecture_validations
    WHERE configuration_id = p_configuration_id
      AND experiment_id IS NULL;

    SELECT COUNT(*)
    INTO actual_encoder_layers
    FROM architecture_layers
    WHERE configuration_id = p_configuration_id
      AND layer_type = 'ENCODER'
      AND enabled = TRUE;

    SELECT COUNT(*)
    INTO actual_decoder_layers
    FROM architecture_layers
    WHERE configuration_id = p_configuration_id
      AND layer_type = 'DECODER'
      AND enabled = TRUE;

    INSERT INTO architecture_validations (
        configuration_id,
        validation_rule,
        result,
        details
    )
    VALUES (
        p_configuration_id,
        'ATTENTION_HEAD_DIVISIBILITY',
        'PASSED',
        'Model dimension is divisible by the number of attention heads.'
    );

    INSERT INTO architecture_validations (
        configuration_id,
        validation_rule,
        result,
        details
    )
    VALUES (
        p_configuration_id,
        'ENCODER_LAYER_COUNT',
        CASE
            WHEN actual_encoder_layers = config.encoder_layers
            THEN 'PASSED'::validation_status
            ELSE 'FAILED'::validation_status
        END,
        FORMAT(
            'Expected %s encoder layers; configured %s.',
            config.encoder_layers,
            actual_encoder_layers
        )
    );

    INSERT INTO architecture_validations (
        configuration_id,
        validation_rule,
        result,
        details
    )
    VALUES (
        p_configuration_id,
        'DECODER_LAYER_COUNT',
        CASE
            WHEN actual_decoder_layers = config.decoder_layers
            THEN 'PASSED'::validation_status
            ELSE 'FAILED'::validation_status
        END,
        FORMAT(
            'Expected %s decoder layers; configured %s.',
            config.decoder_layers,
            actual_decoder_layers
        )
    );

    IF config.architecture = 'ENCODER_DECODER' THEN
        IF actual_encoder_layers <> config.encoder_layers
           OR actual_decoder_layers <> config.decoder_layers THEN
            RAISE EXCEPTION
                'Architecture layer validation failed for configuration %',
                p_configuration_id;
        END IF;
    END IF;
END;
$$;

-- ============================================================
-- 19. MERGEABLE ARCHITECTURE REPORTING VIEW
-- ============================================================

CREATE OR REPLACE VIEW architecture_overview AS
SELECT
    mc.configuration_id,
    mc.model_name,
    mc.architecture,
    mc.vocabulary_size,
    mc.d_model,
    mc.number_of_heads,
    mc.d_ff,
    mc.encoder_layers AS expected_encoder_layers,
    mc.decoder_layers AS expected_decoder_layers,

    COUNT(DISTINCT al.layer_id)
        FILTER (WHERE al.layer_type = 'ENCODER')
        AS configured_encoder_layers,

    COUNT(DISTINCT al.layer_id)
        FILTER (WHERE al.layer_type = 'DECODER')
        AS configured_decoder_layers,

    COUNT(DISTINCT ac.component_id)
        AS component_count,

    COUNT(DISTINCT rc.residual_id)
        AS residual_connection_count,

    COUNT(DISTINCT nc.normalization_id)
        AS normalization_count

FROM model_configurations mc

LEFT JOIN architecture_layers al
    ON al.configuration_id = mc.configuration_id
    AND al.enabled = TRUE

LEFT JOIN architecture_components ac
    ON ac.layer_id = al.layer_id

LEFT JOIN residual_connections rc
    ON rc.layer_id = al.layer_id

LEFT JOIN normalization_configurations nc
    ON nc.layer_id = al.layer_id

GROUP BY
    mc.configuration_id,
    mc.model_name,
    mc.architecture,
    mc.vocabulary_size,
    mc.d_model,
    mc.number_of_heads,
    mc.d_ff,
    mc.encoder_layers,
    mc.decoder_layers;

-- ============================================================
-- 20. EXPERIMENT METRICS REPORTING VIEW
-- ============================================================

CREATE OR REPLACE VIEW experiment_performance AS
SELECT
    e.experiment_id,
    e.experiment_name,
    e.status,
    e.execution_mode,

    COUNT(DISTINCT er.run_id) AS total_runs,

    ROUND(
        AVG(er.execution_duration_ms)::NUMERIC,
        3
    ) AS average_execution_ms,

    ROUND(
        MAX(er.execution_duration_ms)::NUMERIC,
        3
    ) AS maximum_execution_ms,

    ROUND(
        AVG(er.memory_usage_mb)::NUMERIC,
        3
    ) AS average_memory_mb

FROM experiments e

LEFT JOIN execution_runs er
    ON er.experiment_id = e.experiment_id

GROUP BY
    e.experiment_id,
    e.experiment_name,
    e.status,
    e.execution_mode;

-- ============================================================
-- 21. SAMPLE MODEL CONFIGURATION
-- ============================================================

INSERT INTO model_configurations (
    model_name,
    architecture,
    vocabulary_size,
    d_model,
    number_of_heads,
    d_ff,
    encoder_layers,
    decoder_layers,
    maximum_sequence_length,
    normalization_epsilon,
    dropout_rate,
    random_seed
)
VALUES
(
    'Enterprise Translation Transformer',
    'ENCODER_DECODER',
    16000,
    512,
    8,
    2048,
    6,
    6,
    512,
    0.00001,
    0.1,
    42
),
(
    'Compact Encoder Transformer',
    'ENCODER_ONLY',
    12000,
    256,
    8,
    1024,
    4,
    0,
    256,
    0.00001,
    0.1,
    100
),
(
    'Compact Autoregressive Transformer',
    'DECODER_ONLY',
    12000,
    256,
    8,
    1024,
    0,
    4,
    256,
    0.00001,
    0.1,
    200
);

-- ============================================================
-- 22. BUILD ENCODER AND DECODER LAYERS
-- ============================================================

INSERT INTO architecture_layers (
    configuration_id,
    layer_name,
    layer_type,
    layer_index,
    input_dimension,
    output_dimension
)
SELECT
    configuration_id,
    FORMAT('Encoder Layer %s', index),
    'ENCODER',
    index,
    d_model,
    d_model
FROM model_configurations
CROSS JOIN LATERAL
    generate_series(0, encoder_layers - 1) AS index
WHERE encoder_layers > 0;

INSERT INTO architecture_layers (
    configuration_id,
    layer_name,
    layer_type,
    layer_index,
    input_dimension,
    output_dimension
)
SELECT
    configuration_id,
    FORMAT('Decoder Layer %s', index),
    'DECODER',
    index,
    d_model,
    d_model
FROM model_configurations
CROSS JOIN LATERAL
    generate_series(0, decoder_layers - 1) AS index
WHERE decoder_layers > 0;

-- ============================================================
-- 23. REGISTER COMPONENTS
-- ============================================================

INSERT INTO architecture_components (
    layer_id,
    component,
    component_order,
    input_dimension,
    output_dimension,
    residual_enabled,
    normalization_enabled,
    activation_function,
    parameters
)
SELECT
    layer_id,
    component,
    component_order,
    input_dimension,
    output_dimension,
    residual_enabled,
    normalization_enabled,
    activation_function,
    parameters
FROM (
    SELECT
        al.layer_id,
        al.input_dimension,
        al.output_dimension,
        v.component,
        v.component_order,
        v.residual_enabled,
        v.normalization_enabled,
        v.activation_function,
        v.parameters
    FROM architecture_layers al
    CROSS JOIN LATERAL (
        VALUES
        (
            'MULTI_HEAD_ATTENTION'::component_type,
            1,
            FALSE,
            FALSE,
            NULL::VARCHAR,
            '{"purpose":"attention_projection"}'::JSONB
        ),
        (
            'RESIDUAL_CONNECTION'::component_type,
            2,
            TRUE,
            FALSE,
            NULL::VARCHAR,
            '{"purpose":"attention_skip_connection"}'::JSONB
        ),
        (
            'LAYER_NORMALIZATION'::component_type,
            3,
            FALSE,
            TRUE,
            NULL::VARCHAR,
            '{"purpose":"attention_normalization"}'::JSONB
        ),
        (
            'FEED_FORWARD'::component_type,
            4,
            FALSE,
            FALSE,
            'GELU'::VARCHAR,
            '{"purpose":"position_wise_network"}'::JSONB
        ),
        (
            'RESIDUAL_CONNECTION'::component_type,
            5,
            TRUE,
            FALSE,
            NULL::VARCHAR,
            '{"purpose":"feed_forward_skip_connection"}'::JSONB
        ),
        (
            'LAYER_NORMALIZATION'::component_type,
            6,
            FALSE,
            TRUE,
            NULL::VARCHAR,
            '{"purpose":"feed_forward_normalization"}'::JSONB
        )
    ) AS v(
        component,
        component_order,
        residual_enabled,
        normalization_enabled,
        activation_function,
        parameters
    )
    WHERE al.layer_type = 'ENCODER'

    UNION ALL

    SELECT
        al.layer_id,
        al.input_dimension,
        al.output_dimension,
        v.component,
        v.component_order,
        v.residual_enabled,
        v.normalization_enabled,
        v.activation_function,
        v.parameters
    FROM architecture_layers al
    CROSS JOIN LATERAL (
        VALUES
        (
            'CAUSAL_SELF_ATTENTION'::component_type,
            1,
            FALSE,
            FALSE,
            NULL::VARCHAR,
            '{"mask":"causal"}'::JSONB
        ),
        (
            'RESIDUAL_CONNECTION'::component_type,
            2,
            TRUE,
            FALSE,
            NULL::VARCHAR,
            '{"purpose":"masked_attention_skip"}'::JSONB
        ),
        (
            'LAYER_NORMALIZATION'::component_type,
            3,
            FALSE,
            TRUE,
            NULL::VARCHAR,
            '{"purpose":"masked_attention_normalization"}'::JSONB
        ),
        (
            'CROSS_ATTENTION'::component_type,
            4,
            FALSE,
            FALSE,
            NULL::VARCHAR,
            '{"query_source":"decoder","key_value_source":"encoder"}'::JSONB
        ),
        (
            'RESIDUAL_CONNECTION'::component_type,
            5,
            TRUE,
            FALSE,
            NULL::VARCHAR,
            '{"purpose":"cross_attention_skip"}'::JSONB
        ),
        (
            'LAYER_NORMALIZATION'::component_type,
            6,
            FALSE,
            TRUE,
            NULL::VARCHAR,
            '{"purpose":"cross_attention_normalization"}'::JSONB
        ),
        (
            'FEED_FORWARD'::component_type,
            7,
            FALSE,
            FALSE,
            'GELU'::VARCHAR,
            '{"purpose":"position_wise_network"}'::JSONB
        ),
        (
            'RESIDUAL_CONNECTION'::component_type,
            8,
            TRUE,
            FALSE,
            NULL::VARCHAR,
            '{"purpose":"feed_forward_skip"}'::JSONB
        ),
        (
            'LAYER_NORMALIZATION'::component_type,
            9,
            FALSE,
            TRUE,
            NULL::VARCHAR,
            '{"purpose":"feed_forward_normalization"}'::JSONB
        )
    ) AS v(
        component,
        component_order,
        residual_enabled,
        normalization_enabled,
        activation_function,
        parameters
    )
    WHERE al.layer_type = 'DECODER'
) AS component_definitions;

-- ============================================================
-- 24. REGISTER ATTENTION POLICIES
-- ============================================================

INSERT INTO attention_configurations (
    layer_id,
    attention_mode,
    number_of_heads,
    head_dimension,
    uses_causal_mask,
    uses_padding_mask
)
SELECT
    al.layer_id,
    CASE
        WHEN al.layer_type = 'ENCODER'
            THEN 'MULTI_HEAD_ATTENTION'::component_type
        ELSE 'CAUSAL_SELF_ATTENTION'::component_type
    END,
    mc.number_of_heads,
    mc.d_model / mc.number_of_heads,
    al.layer_type = 'DECODER',
    TRUE
FROM architecture_layers al
JOIN model_configurations mc
    ON mc.configuration_id = al.configuration_id;

-- Register decoder cross-attention separately.
INSERT INTO attention_configurations (
    layer_id,
    attention_mode,
    number_of_heads,
    head_dimension,
    uses_causal_mask,
    uses_padding_mask
)
SELECT
    al.layer_id,
    'CROSS_ATTENTION',
    mc.number_of_heads,
    mc.d_model / mc.number_of_heads,
    FALSE,
    TRUE
FROM architecture_layers al
JOIN model_configurations mc
    ON mc.configuration_id = al.configuration_id
WHERE al.layer_type = 'DECODER';

-- ============================================================
-- 25. REGISTER NORMALIZATION POLICIES
-- ============================================================

INSERT INTO normalization_configurations (
    layer_id,
    component_id,
    normalization_name,
    normalized_dimension,
    epsilon,
    placement
)
SELECT
    al.layer_id,
    ac.component_id,
    FORMAT('Normalization %s', ac.component_order),
    al.output_dimension,
    mc.normalization_epsilon,
    'POST_NORM'
FROM architecture_layers al
JOIN architecture_components ac
    ON ac.layer_id = al.layer_id
    AND ac.component = 'LAYER_NORMALIZATION'
JOIN model_configurations mc
    ON mc.configuration_id = al.configuration_id;

-- ============================================================
-- 26. REGISTER FEED-FORWARD NETWORKS
-- ============================================================

INSERT INTO feed_forward_configurations (
    layer_id,
    input_dimension,
    hidden_dimension,
    output_dimension,
    activation_function
)
SELECT
    al.layer_id,
    mc.d_model,
    mc.d_ff,
    mc.d_model,
    'GELU'
FROM architecture_layers al
JOIN model_configurations mc
    ON mc.configuration_id = al.configuration_id
WHERE al.layer_type IN ('ENCODER', 'DECODER');

-- ============================================================
-- 27. REGISTER RESIDUAL CONNECTIONS
-- ============================================================

INSERT INTO residual_connections (
    layer_id,
    source_component_id,
    target_component_id,
    dimension
)
SELECT
    source.layer_id,
    source.component_id,
    target.component_id,
    source.output_dimension
FROM architecture_components source
JOIN architecture_components target
    ON target.layer_id = source.layer_id
JOIN architecture_layers al
    ON al.layer_id = source.layer_id
WHERE source.component = 'MULTI_HEAD_ATTENTION'
  AND target.component = 'RESIDUAL_CONNECTION'
  AND target.component_order = 2
  AND al.layer_type = 'ENCODER';

INSERT INTO residual_connections (
    layer_id,
    source_component_id,
    target_component_id,
    dimension
)
SELECT
    source.layer_id,
    source.component_id,
    target.component_id,
    source.output_dimension
FROM architecture_components source
JOIN architecture_components target
    ON target.layer_id = source.layer_id
JOIN architecture_layers al
    ON al.layer_id = source.layer_id
WHERE (
        (
            al.layer_type = 'ENCODER'
            AND source.component = 'FEED_FORWARD'
            AND target.component_order = 5
        )
        OR
        (
            al.layer_type = 'DECODER'
            AND source.component IN (
                'CAUSAL_SELF_ATTENTION',
                'CROSS_ATTENTION',
                'FEED_FORWARD'
            )
            AND target.component = 'RESIDUAL_CONNECTION'
            AND (
                (source.component_order = 1 AND target.component_order = 2)
                OR
                (source.component_order = 4 AND target.component_order = 5)
                OR
                (source.component_order = 7 AND target.component_order = 8)
            )
        )
    )
  AND target.component = 'RESIDUAL_CONNECTION';

-- ============================================================
-- 28. REGISTER EXPERIMENTS
-- ============================================================

INSERT INTO experiments (
    configuration_id,
    experiment_name,
    status,
    execution_mode,
    dataset_name,
    dataset_version,
    requested_by
)
SELECT
    configuration_id,
    model_name || ' - Baseline Inference',
    'CREATED',
    'INFERENCE',
    'Parallel Text Dataset',
    '1.0',
    'research-engineering'
FROM model_configurations;

-- ============================================================
-- 29. SAMPLE EXECUTION RUNS
-- ============================================================

INSERT INTO execution_runs (
    experiment_id,
    execution_number,
    status,
    input_sequence_length,
    target_sequence_length,
    batch_size,
    execution_duration_ms,
    memory_usage_mb
)
SELECT
    experiment_id,
    1,
    'COMPLETED',
    64,
    32,
    16,
    145.75,
    512.50
FROM experiments
WHERE execution_mode = 'INFERENCE'
  AND experiment_name LIKE '%Translation Transformer%';

INSERT INTO execution_runs (
    experiment_id,
    execution_number,
    status,
    input_sequence_length,
    target_sequence_length,
    batch_size,
    execution_duration_ms,
    memory_usage_mb
)
SELECT
    experiment_id,
    1,
    'FAILED',
    128,
    64,
    32,
    NULL,
    NULL
FROM experiments
WHERE experiment_name LIKE '%Compact Encoder%'
  AND execution_mode = 'INFERENCE';

-- ============================================================
-- 30. SAMPLE METRICS
-- ============================================================

INSERT INTO execution_metrics (
    run_id,
    metric_name,
    metric_value,
    metric_unit
)
SELECT
    run_id,
    'THROUGHPUT',
    1750.0,
    'TOKENS_PER_SECOND'
FROM execution_runs
WHERE status = 'COMPLETED';

INSERT INTO execution_metrics (
    run_id,
    metric_name,
    metric_value,
    metric_unit
)
SELECT
    run_id,
    'ATTENTION_MEMORY',
    128.0,
    'MB'
FROM execution_runs
WHERE status = 'COMPLETED';

-- ============================================================
-- 31. CONFIGURATION VALIDATION EXECUTION
-- ============================================================

CALL validate_architecture(1);

-- ============================================================
-- 32. RETRIEVAL: MODEL ARCHITECTURES
-- ============================================================

SELECT *
FROM architecture_overview
ORDER BY configuration_id;

-- ============================================================
-- 33. RETRIEVAL: LAYER COMPONENTS
-- ============================================================

SELECT
    mc.model_name,
    al.layer_type,
    al.layer_index,
    ac.component_order,
    ac.component,
    ac.input_dimension,
    ac.output_dimension,
    ac.residual_enabled,
    ac.normalization_enabled
FROM model_configurations mc
JOIN architecture_layers al
    ON al.configuration_id = mc.configuration_id
JOIN architecture_components ac
    ON ac.layer_id = al.layer_id
ORDER BY
    mc.configuration_id,
    al.layer_type,
    al.layer_index,
    ac.component_order;

-- ============================================================
-- 34. VALIDATION: ARCHITECTURE COMPLIANCE
-- ============================================================

SELECT
    mc.model_name,
    av.validation_rule,
    av.result,
    av.details
FROM architecture_validations av
JOIN model_configurations mc
    ON mc.configuration_id = av.configuration_id
ORDER BY
    mc.configuration_id,
    av.validation_id;

-- ============================================================
-- 35. AGGREGATION: ATTENTION CONFIGURATIONS
-- ============================================================

SELECT
    ac.attention_mode,
    COUNT(*) AS number_of_attention_modules,
    SUM(ac.number_of_heads) AS total_attention_heads,
    AVG(ac.head_dimension) AS average_head_dimension
FROM attention_configurations ac
GROUP BY ac.attention_mode
ORDER BY ac.attention_mode;

-- ============================================================
-- 36. EVALUATION: RESIDUAL AND NORMALIZATION COVERAGE
-- ============================================================

SELECT
    mc.model_name,
    COUNT(DISTINCT al.layer_id) AS total_layers,
    COUNT(DISTINCT rc.residual_id) AS residual_connections,
    COUNT(DISTINCT nc.normalization_id) AS normalization_modules,
    CASE
        WHEN COUNT(DISTINCT rc.residual_id) > 0
         AND COUNT(DISTINCT nc.normalization_id) > 0
        THEN 'CONFIGURED'
        ELSE 'INCOMPLETE'
    END AS architecture_status
FROM model_configurations mc
LEFT JOIN architecture_layers al
    ON al.configuration_id = mc.configuration_id
LEFT JOIN residual_connections rc
    ON rc.layer_id = al.layer_id
LEFT JOIN normalization_configurations nc
    ON nc.layer_id = al.layer_id
GROUP BY mc.configuration_id, mc.model_name
ORDER BY mc.configuration_id;

-- ============================================================
-- 37. REPORTING: EXPERIMENT PERFORMANCE
-- ============================================================

SELECT *
FROM experiment_performance
ORDER BY experiment_id;

-- ============================================================
-- 38. CTE: IDENTIFY INCOMPLETE ARCHITECTURES
-- ============================================================

WITH layer_counts AS (
    SELECT
        mc.configuration_id,
        mc.model_name,
        mc.encoder_layers,
        mc.decoder_layers,

        COUNT(*) FILTER (
            WHERE al.layer_type = 'ENCODER'
              AND al.enabled
        ) AS actual_encoder_layers,

        COUNT(*) FILTER (
            WHERE al.layer_type = 'DECODER'
              AND al.enabled
        ) AS actual_decoder_layers

    FROM model_configurations mc
    LEFT JOIN architecture_layers al
        ON al.configuration_id = mc.configuration_id

    GROUP BY
        mc.configuration_id,
        mc.model_name,
        mc.encoder_layers,
        mc.decoder_layers
)
SELECT
    *,
    CASE
        WHEN encoder_layers = actual_encoder_layers
         AND decoder_layers = actual_decoder_layers
        THEN 'VALID'
        ELSE 'INCOMPLETE'
    END AS validation_result
FROM layer_counts;

-- ============================================================
-- 39. TRANSACTIONAL EXPERIMENT FAILURE HANDLING
-- ============================================================

SAVEPOINT experiment_update;

-- A failed run is recorded without deleting its execution history.
UPDATE experiments
SET
    status = 'VALIDATING'
WHERE experiment_id = 1
  AND status = 'CREATED';

UPDATE experiments
SET
    status = 'READY'
WHERE experiment_id = 1
  AND status = 'VALIDATING';

UPDATE experiments
SET
    status = 'RUNNING',
    started_at = CURRENT_TIMESTAMP
WHERE experiment_id = 1
  AND status = 'READY';

-- The following updates the experiment only when a failed
-- execution is actually recorded.
UPDATE experiments e
SET
    status = 'FAILED',
    failure_reason = 'A recorded execution failed validation.'
WHERE e.experiment_id = 2
  AND e.status = 'CREATED'
  AND EXISTS (
      SELECT 1
      FROM execution_runs er
      WHERE er.experiment_id = e.experiment_id
        AND er.status = 'FAILED'
  );

-- ============================================================
-- 40. SECURITY: READ-ONLY REPORTING VIEW
-- ============================================================

CREATE OR REPLACE VIEW public_model_catalog AS
SELECT
    configuration_id,
    model_name,
    architecture,
    vocabulary_size,
    d_model,
    number_of_heads,
    d_ff,
    encoder_layers,
    decoder_layers,
    maximum_sequence_length,
    created_at
FROM model_configurations;

-- Production deployments should assign application roles
-- explicit schema, table, and procedure permissions.
-- They should not grant unrestricted access to model metadata.

COMMIT;

-- ============================================================
-- END OF TRANSFORMER ARCHITECTURE DATABASE
-- ============================================================
