/*
===============================================================================
PARAMETER-EFFICIENT FINE-TUNING RESOURCE ESTIMATOR
PostgreSQL 14+

Supported techniques:
1. Full Fine-Tuning
2. LoRA
3. Adapter-Based Fine-Tuning
4. QLoRA

Calculates:
- Total base parameters
- Trainable parameters
- Frozen parameters
- Trainable parameter reduction
- Base model storage
- Trainable weight storage
- Gradient storage
- Adam optimizer storage
- Estimated total memory

All memory calculations use bytes.
===============================================================================
*/

BEGIN;

CREATE SCHEMA IF NOT EXISTS peft;

CREATE TABLE IF NOT EXISTS peft.model_configurations (
    configuration_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    configuration_name VARCHAR(100) NOT NULL UNIQUE,

    input_dimension BIGINT NOT NULL
        CHECK (input_dimension > 0),

    output_dimension BIGINT NOT NULL
        CHECK (output_dimension > 0),

    lora_rank BIGINT NOT NULL
        CHECK (lora_rank > 0),

    adapter_dimension BIGINT NOT NULL
        CHECK (adapter_dimension > 0),

    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,

    CONSTRAINT valid_lora_rank
        CHECK (lora_rank <= LEAST(input_dimension, output_dimension)),

    CONSTRAINT valid_adapter_dimension
        CHECK (adapter_dimension <= output_dimension)
);


CREATE TABLE IF NOT EXISTS peft.estimation_results (
    result_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    configuration_id BIGINT NOT NULL
        REFERENCES peft.model_configurations(configuration_id)
        ON DELETE CASCADE,

    method VARCHAR(20) NOT NULL
        CHECK (method IN ('FULL', 'LORA', 'ADAPTER', 'QLORA')),

    total_parameters NUMERIC(30, 0) NOT NULL,

    trainable_parameters NUMERIC(30, 0) NOT NULL,

    frozen_parameters NUMERIC(30, 0) NOT NULL,

    base_precision_bits INTEGER NOT NULL,

    base_memory_bytes NUMERIC(30, 0) NOT NULL,

    trainable_memory_bytes NUMERIC(30, 0) NOT NULL,

    gradient_memory_bytes NUMERIC(30, 0) NOT NULL,

    optimizer_memory_bytes NUMERIC(30, 0) NOT NULL,

    total_memory_bytes NUMERIC(30, 0) NOT NULL,

    reduction_percentage NUMERIC(10, 4) NOT NULL,

    estimated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,

    CONSTRAINT valid_parameter_counts CHECK (
        total_parameters > 0
        AND trainable_parameters > 0
        AND frozen_parameters >= 0
        AND trainable_parameters + frozen_parameters = total_parameters
    ),

    CONSTRAINT valid_precision CHECK (
        base_precision_bits IN (4, 8, 16, 32)
    ),

    CONSTRAINT valid_memory CHECK (
        base_memory_bytes >= 0
        AND trainable_memory_bytes >= 0
        AND gradient_memory_bytes >= 0
        AND optimizer_memory_bytes >= 0
        AND total_memory_bytes >= 0
    ),

    CONSTRAINT valid_reduction CHECK (
        reduction_percentage BETWEEN 0 AND 100
    )
);


/*
Create or update a model configuration.
*/
CREATE OR REPLACE FUNCTION peft.register_configuration(
    p_name VARCHAR,
    p_input_dimension BIGINT,
    p_output_dimension BIGINT,
    p_lora_rank BIGINT,
    p_adapter_dimension BIGINT
)
RETURNS BIGINT
LANGUAGE plpgsql
AS $$
DECLARE
    v_id BIGINT;
BEGIN
    IF p_name IS NULL OR LENGTH(TRIM(p_name)) = 0 THEN
        RAISE EXCEPTION 'Configuration name cannot be empty.';
    END IF;

    IF p_input_dimension IS NULL OR p_input_dimension <= 0
       OR p_output_dimension IS NULL OR p_output_dimension <= 0
       OR p_lora_rank IS NULL OR p_lora_rank <= 0
       OR p_adapter_dimension IS NULL OR p_adapter_dimension <= 0
    THEN
        RAISE EXCEPTION 'All model dimensions must be positive.';
    END IF;

    IF p_lora_rank > LEAST(p_input_dimension, p_output_dimension) THEN
        RAISE EXCEPTION 'LoRA rank exceeds the smaller model dimension.';
    END IF;

    IF p_adapter_dimension > p_output_dimension THEN
        RAISE EXCEPTION 'Adapter dimension exceeds output dimension.';
    END IF;

    INSERT INTO peft.model_configurations (
        configuration_name,
        input_dimension,
        output_dimension,
        lora_rank,
        adapter_dimension
    )
    VALUES (
        TRIM(p_name),
        p_input_dimension,
        p_output_dimension,
        p_lora_rank,
        p_adapter_dimension
    )
    ON CONFLICT (configuration_name)
    DO UPDATE SET
        input_dimension = EXCLUDED.input_dimension,
        output_dimension = EXCLUDED.output_dimension,
        lora_rank = EXCLUDED.lora_rank,
        adapter_dimension = EXCLUDED.adapter_dimension
    RETURNING configuration_id INTO v_id;

    RETURN v_id;
END;
$$;


/*
Calculate one PEFT method for a registered model configuration.

Memory assumptions:
- Base weights: method-specific precision.
- Trainable weights: FP32.
- Gradients: FP32.
- Adam optimizer: two FP32 states per trainable parameter.
*/
CREATE OR REPLACE FUNCTION peft.estimate(
    p_configuration_id BIGINT,
    p_method VARCHAR
)
RETURNS TABLE (
    method VARCHAR,
    total_parameters NUMERIC,
    trainable_parameters NUMERIC,
    frozen_parameters NUMERIC,
    base_precision_bits INTEGER,
    base_memory_bytes NUMERIC,
    trainable_memory_bytes NUMERIC,
    gradient_memory_bytes NUMERIC,
    optimizer_memory_bytes NUMERIC,
    total_memory_bytes NUMERIC,
    reduction_percentage NUMERIC
)
LANGUAGE plpgsql
AS $$
DECLARE
    v_input NUMERIC;
    v_output NUMERIC;
    v_rank NUMERIC;
    v_adapter NUMERIC;

    v_total NUMERIC;
    v_trainable NUMERIC;
    v_frozen NUMERIC;

    v_precision INTEGER;
    v_base_memory NUMERIC;
    v_trainable_memory NUMERIC;
    v_gradient_memory NUMERIC;
    v_optimizer_memory NUMERIC;
    v_total_memory NUMERIC;
    v_reduction NUMERIC;

    v_method VARCHAR;
BEGIN
    SELECT
        input_dimension,
        output_dimension,
        lora_rank,
        adapter_dimension
    INTO
        v_input,
        v_output,
        v_rank,
        v_adapter
    FROM peft.model_configurations
    WHERE configuration_id = p_configuration_id;

    IF NOT FOUND THEN
        RAISE EXCEPTION 'Configuration % does not exist.',
            p_configuration_id;
    END IF;

    IF p_method IS NULL THEN
        RAISE EXCEPTION 'PEFT method cannot be NULL.';
    END IF;

    v_method := UPPER(TRIM(p_method));

    v_total := v_input * v_output;

    CASE v_method
        WHEN 'FULL' THEN
            v_trainable := v_total;
            v_precision := 32;

        WHEN 'LORA' THEN
            v_trainable := v_rank * (v_input + v_output);
            v_precision := 32;

        WHEN 'QLORA' THEN
            v_trainable := v_rank * (v_input + v_output);
            v_precision := 4;

        WHEN 'ADAPTER' THEN
            /*
            Down projection:
                input_dimension * adapter_dimension

            Up projection:
                adapter_dimension * output_dimension

            Biases:
                adapter_dimension + output_dimension
            */
            v_trainable :=
                (v_input * v_adapter)
                + (v_adapter * v_output)
                + v_adapter
                + v_output;

            v_precision := 32;

        ELSE
            RAISE EXCEPTION
                'Unsupported PEFT method: %. Use FULL, LORA, ADAPTER, or QLORA.',
                v_method;
    END CASE;

    IF v_trainable <= 0 OR v_trainable > v_total THEN
        RAISE EXCEPTION
            'Invalid trainable parameter count: % for base parameters: %.',
            v_trainable,
            v_total;
    END IF;

    v_frozen := v_total - v_trainable;

    v_base_memory := v_frozen * v_precision / 8;

    v_trainable_memory := v_trainable * 4;

    v_gradient_memory := v_trainable * 4;

    v_optimizer_memory := v_trainable * 8;

    v_total_memory :=
        v_base_memory
        + v_trainable_memory
        + v_gradient_memory
        + v_optimizer_memory;

    v_reduction :=
        (1 - v_trainable / v_total) * 100;

    RETURN QUERY
    SELECT
        v_method,
        v_total,
        v_trainable,
        v_frozen,
        v_precision,
        v_base_memory,
        v_trainable_memory,
        v_gradient_memory,
        v_optimizer_memory,
        v_total_memory,
        ROUND(v_reduction, 4);
END;
$$;


/*
Calculate and persist estimates for all four methods.
Invalid methods are rejected by the estimation function.
*/
CREATE OR REPLACE FUNCTION peft.compare_methods(
    p_configuration_id BIGINT
)
RETURNS TABLE (
    method VARCHAR,
    trainable_parameters NUMERIC,
    frozen_parameters NUMERIC,
    reduction_percentage NUMERIC,
    total_memory_bytes NUMERIC
)
LANGUAGE plpgsql
AS $$
DECLARE
    v_method VARCHAR;
    v_result RECORD;
BEGIN
    IF NOT EXISTS (
        SELECT 1
        FROM peft.model_configurations
        WHERE configuration_id = p_configuration_id
    ) THEN
        RAISE EXCEPTION 'Configuration % does not exist.',
            p_configuration_id;
    END IF;

    FOREACH v_method IN ARRAY ARRAY[
        'FULL',
        'LORA',
        'ADAPTER',
        'QLORA'
    ]
    LOOP
        SELECT *
        INTO v_result
        FROM peft.estimate(p_configuration_id, v_method);

        INSERT INTO peft.estimation_results (
            configuration_id,
            method,
            total_parameters,
            trainable_parameters,
            frozen_parameters,
            base_precision_bits,
            base_memory_bytes,
            trainable_memory_bytes,
            gradient_memory_bytes,
            optimizer_memory_bytes,
            total_memory_bytes,
            reduction_percentage
        )
        VALUES (
            p_configuration_id,
            v_result.method,
            v_result.total_parameters,
            v_result.trainable_parameters,
            v_result.frozen_parameters,
            v_result.base_precision_bits,
            v_result.base_memory_bytes,
            v_result.trainable_memory_bytes,
            v_result.gradient_memory_bytes,
            v_result.optimizer_memory_bytes,
            v_result.total_memory_bytes,
            v_result.reduction_percentage
        );

        method := v_result.method;
        trainable_parameters := v_result.trainable_parameters;
        frozen_parameters := v_result.frozen_parameters;
        reduction_percentage := v_result.reduction_percentage;
        total_memory_bytes := v_result.total_memory_bytes;

        RETURN NEXT;
    END LOOP;
END;
$$;


/*
Human-readable memory conversion.
*/
CREATE OR REPLACE FUNCTION peft.format_bytes(
    p_bytes NUMERIC
)
RETURNS TEXT
LANGUAGE plpgsql
IMMUTABLE
STRICT
AS $$
DECLARE
    v_size NUMERIC := p_bytes;
    v_units TEXT[] := ARRAY['B', 'KB', 'MB', 'GB', 'TB'];
    v_index INTEGER := 1;
BEGIN
    IF p_bytes < 0 THEN
        RAISE EXCEPTION 'Byte count cannot be negative.';
    END IF;

    WHILE v_size >= 1024 AND v_index < 5 LOOP
        v_size := v_size / 1024;
        v_index := v_index + 1;
    END LOOP;

    RETURN ROUND(v_size, 2)::TEXT || ' ' || v_units[v_index];
END;
$$;


/*
===============================================================================
EXECUTION EXAMPLE
===============================================================================
*/

DO $$
DECLARE
    v_configuration_id BIGINT;
BEGIN
    v_configuration_id := peft.register_configuration(
        'example_transformer_layer',
        4096,
        4096,
        8,
        64
    );

    RAISE NOTICE 'Registered configuration ID: %',
        v_configuration_id;
END;
$$;


/*
Display comparative results.
*/
SELECT
    method,
    trainable_parameters,
    frozen_parameters,
    reduction_percentage,
    peft.format_bytes(total_memory_bytes) AS estimated_memory
FROM peft.compare_methods(1);


/*
Detailed historical results.
*/
SELECT
    result_id,
    configuration_id,
    method,
    total_parameters,
    trainable_parameters,
    frozen_parameters,
    base_precision_bits,
    peft.format_bytes(base_memory_bytes) AS base_memory,
    peft.format_bytes(trainable_memory_bytes) AS trainable_memory,
    peft.format_bytes(gradient_memory_bytes) AS gradient_memory,
    peft.format_bytes(optimizer_memory_bytes) AS optimizer_memory,
    peft.format_bytes(total_memory_bytes) AS total_memory,
    reduction_percentage,
    estimated_at
FROM peft.estimation_results
ORDER BY estimated_at DESC, result_id DESC;


/*
Retrieve the latest result for each method and configuration.
*/
CREATE OR REPLACE VIEW peft.latest_comparison AS
SELECT DISTINCT ON (configuration_id, method)
    configuration_id,
    method,
    trainable_parameters,
    frozen_parameters,
    total_memory_bytes,
    reduction_percentage,
    estimated_at
FROM peft.estimation_results
ORDER BY
    configuration_id,
    method,
    estimated_at DESC,
    result_id DESC;

COMMIT;
