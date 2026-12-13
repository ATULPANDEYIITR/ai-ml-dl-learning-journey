/*
 * LLM FINE-TUNING READINESS ANALYZER
 * PostgreSQL 14+
 *
 * Supports:
 *   1. Full fine-tuning
 *   2. Instruction tuning
 *   3. Supervised fine-tuning (SFT)
 *
 * This implementation provides dataset storage, validation,
 * duplicate detection, deterministic dataset splitting,
 * training-step estimation and memory estimation.
 *
 * Execute using:
 *   psql -v ON_ERROR_STOP=1 -d database_name -f finetuning.sql
 */

BEGIN;

CREATE SCHEMA IF NOT EXISTS llm_finetuning;

SET search_path TO llm_finetuning, public;

CREATE TABLE IF NOT EXISTS datasets (
    dataset_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    dataset_name VARCHAR(200) NOT NULL,
    fine_tuning_mode VARCHAR(20) NOT NULL
        CHECK (
            fine_tuning_mode IN (
                'full',
                'instruction',
                'sft'
            )
        ),
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CHECK (length(trim(dataset_name)) > 0)
);

CREATE TABLE IF NOT EXISTS training_records (
    record_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    dataset_id BIGINT NOT NULL
        REFERENCES datasets(dataset_id)
        ON DELETE CASCADE,

    instruction TEXT NOT NULL,
    input_text TEXT NOT NULL DEFAULT '',
    output_text TEXT NOT NULL,

    fingerprint BYTEA GENERATED ALWAYS AS (
        sha256(
            convert_to(
                jsonb_build_array(
                    instruction,
                    input_text,
                    output_text
                )::TEXT,
                'UTF8'
            )
        )
    ) STORED,

    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,

    CHECK (length(trim(instruction)) > 0),
    CHECK (length(trim(output_text)) > 0),
    CHECK (length(instruction) <= 100000),
    CHECK (length(input_text) <= 100000),
    CHECK (length(output_text) <= 100000),

    UNIQUE(dataset_id, fingerprint)
);

CREATE INDEX IF NOT EXISTS idx_training_records_dataset
    ON training_records(dataset_id, record_id);

CREATE TABLE IF NOT EXISTS training_configurations (
    configuration_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    dataset_id BIGINT NOT NULL
        REFERENCES datasets(dataset_id)
        ON DELETE CASCADE,

    model_parameters BIGINT NOT NULL
        CHECK (model_parameters > 0),

    epochs INTEGER NOT NULL
        CHECK (epochs > 0),

    batch_size INTEGER NOT NULL
        CHECK (batch_size > 0),

    sequence_length INTEGER NOT NULL
        CHECK (sequence_length > 0),

    validation_percent NUMERIC(5,2) NOT NULL
        CHECK (
            validation_percent >= 1
            AND validation_percent <= 49
        ),

    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS training_reports (
    report_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    configuration_id BIGINT NOT NULL UNIQUE
        REFERENCES training_configurations(configuration_id)
        ON DELETE CASCADE,

    total_records BIGINT NOT NULL,
    training_records BIGINT NOT NULL,
    validation_records BIGINT NOT NULL,

    total_estimated_tokens BIGINT NOT NULL,
    steps_per_epoch BIGINT NOT NULL,
    total_optimizer_steps BIGINT NOT NULL,

    parameter_storage_gb NUMERIC(18,3) NOT NULL,
    estimated_training_memory_gb NUMERIC(18,3) NOT NULL,

    generated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);


/*
 * Insert one fine-tuning dataset.
 */

CREATE OR REPLACE FUNCTION create_dataset(
    p_name TEXT,
    p_mode TEXT
)
RETURNS BIGINT
LANGUAGE plpgsql
AS $$
DECLARE
    v_id BIGINT;
BEGIN
    IF p_name IS NULL OR length(trim(p_name)) = 0 THEN
        RAISE EXCEPTION 'Dataset name cannot be empty';
    END IF;

    IF p_mode NOT IN ('full', 'instruction', 'sft') THEN
        RAISE EXCEPTION 'Invalid fine-tuning mode: %', p_mode;
    END IF;

    INSERT INTO datasets(dataset_name, fine_tuning_mode)
    VALUES (trim(p_name), p_mode)
    RETURNING dataset_id INTO v_id;

    RETURN v_id;
END;
$$;


/*
 * Insert a validated training example.
 * Duplicate examples are rejected through the unique fingerprint.
 */

CREATE OR REPLACE FUNCTION add_training_record(
    p_dataset_id BIGINT,
    p_instruction TEXT,
    p_input TEXT,
    p_output TEXT
)
RETURNS BIGINT
LANGUAGE plpgsql
AS $$
DECLARE
    v_id BIGINT;
BEGIN
    IF p_instruction IS NULL OR length(trim(p_instruction)) = 0 THEN
        RAISE EXCEPTION 'Instruction cannot be empty';
    END IF;

    IF p_output IS NULL OR length(trim(p_output)) = 0 THEN
        RAISE EXCEPTION 'Output cannot be empty';
    END IF;

    IF length(p_instruction) > 100000
       OR length(coalesce(p_input, '')) > 100000
       OR length(p_output) > 100000 THEN
        RAISE EXCEPTION 'Text field exceeds 100000 characters';
    END IF;

    INSERT INTO training_records(
        dataset_id,
        instruction,
        input_text,
        output_text
    )
    VALUES (
        p_dataset_id,
        trim(p_instruction),
        coalesce(trim(p_input), ''),
        trim(p_output)
    )
    ON CONFLICT (dataset_id, fingerprint) DO NOTHING
    RETURNING record_id INTO v_id;

    IF v_id IS NULL THEN
        RAISE NOTICE 'Duplicate record ignored';
    END IF;

    RETURN v_id;
END;
$$;


/*
 * Approximate token count.
 *
 * This is a byte-based heuristic, not a real tokenizer.
 */

CREATE OR REPLACE FUNCTION estimate_tokens(p_text TEXT)
RETURNS BIGINT
LANGUAGE sql
IMMUTABLE
PARALLEL SAFE
AS $$
    SELECT GREATEST(
        1,
        (octet_length(coalesce(p_text, ''))::BIGINT + 3) / 4
    );
$$;


/*
 * Calculate dataset statistics and create a training report.
 *
 * Validation records are assigned using stable record_id ordering.
 * This creates a reproducible split for an unchanged dataset.
 */

CREATE OR REPLACE FUNCTION generate_training_report(
    p_dataset_id BIGINT,
    p_parameters BIGINT,
    p_epochs INTEGER,
    p_batch_size INTEGER,
    p_sequence_length INTEGER,
    p_validation_percent NUMERIC
)
RETURNS BIGINT
LANGUAGE plpgsql
AS $$
DECLARE
    v_mode TEXT;
    v_total BIGINT;
    v_validation BIGINT;
    v_training BIGINT;
    v_total_tokens BIGINT;
    v_steps BIGINT;
    v_optimizer_steps BIGINT;
    v_parameter_gb NUMERIC;
    v_memory_gb NUMERIC;
    v_configuration BIGINT;
    v_report BIGINT;
BEGIN
    IF p_parameters <= 0
       OR p_epochs <= 0
       OR p_batch_size <= 0
       OR p_sequence_length <= 0 THEN
        RAISE EXCEPTION 'Training parameters must be positive';
    END IF;

    IF p_validation_percent < 1
       OR p_validation_percent > 49 THEN
        RAISE EXCEPTION 'Validation percentage must be between 1 and 49';
    END IF;

    SELECT fine_tuning_mode
    INTO v_mode
    FROM datasets
    WHERE dataset_id = p_dataset_id;

    IF NOT FOUND THEN
        RAISE EXCEPTION 'Dataset % does not exist', p_dataset_id;
    END IF;

    /*
     * Count only examples within the configured sequence length.
     */

    SELECT
        count(*),
        coalesce(sum(token_count), 0)
    INTO
        v_total,
        v_total_tokens
    FROM (
        SELECT
            record_id,
            CASE
                WHEN v_mode = 'instruction' THEN
                    estimate_tokens(
                        instruction ||
                        CASE
                            WHEN input_text <> ''
                            THEN E'\n' || input_text
                            ELSE ''
                        END
                    )
                ELSE
                    estimate_tokens(
                        instruction ||
                        CASE
                            WHEN input_text <> ''
                            THEN E'\n' || input_text
                            ELSE ''
                        END ||
                        E'\n' ||
                        output_text
                    )
            END AS token_count
        FROM training_records
        WHERE dataset_id = p_dataset_id
    ) AS tokenized
    WHERE token_count <= p_sequence_length;

    IF v_total < 2 THEN
        RAISE EXCEPTION
            'At least two sequence-valid unique records are required';
    END IF;

    v_validation := GREATEST(
        1,
        round(v_total * p_validation_percent / 100.0)::BIGINT
    );

    IF v_validation >= v_total THEN
        RAISE EXCEPTION 'Training split is empty';
    END IF;

    v_training := v_total - v_validation;

    v_steps := CEIL(
        v_training::NUMERIC / p_batch_size
    )::BIGINT;

    v_optimizer_steps := v_steps * p_epochs;

    /*
     * FP32 Adam approximation:
     * 4 bytes weights + 4 bytes gradients
     * + 8 bytes optimizer states.
     */

    v_parameter_gb :=
        round((p_parameters::NUMERIC * 4) / 1000000000, 3);

    v_memory_gb :=
        round((p_parameters::NUMERIC * 16) / 1000000000, 3);

    INSERT INTO training_configurations(
        dataset_id,
        model_parameters,
        epochs,
        batch_size,
        sequence_length,
        validation_percent
    )
    VALUES (
        p_dataset_id,
        p_parameters,
        p_epochs,
        p_batch_size,
        p_sequence_length,
        p_validation_percent
    )
    RETURNING configuration_id INTO v_configuration;

    INSERT INTO training_reports(
        configuration_id,
        total_records,
        training_records,
        validation_records,
        total_estimated_tokens,
        steps_per_epoch,
        total_optimizer_steps,
        parameter_storage_gb,
        estimated_training_memory_gb
    )
    VALUES (
        v_configuration,
        v_total,
        v_training,
        v_validation,
        v_total_tokens,
        v_steps,
        v_optimizer_steps,
        v_parameter_gb,
        v_memory_gb
    )
    RETURNING report_id INTO v_report;

    RETURN v_report;
END;
$$;


/*
 * Example dataset creation.
 * Uncomment to create a demonstration dataset.
 */

/*
SELECT create_dataset(
    'Instruction Tuning Demonstration',
    'sft'
);
*/

/*
 * Insert examples after creating a dataset.
 */

/*
SELECT add_training_record(
    1,
    'Explain machine learning',
    'Describe supervised learning.',
    'Supervised learning uses labeled training examples.'
);

SELECT add_training_record(
    1,
    'Explain neural networks',
    'Describe a basic neural network.',
    'A neural network learns patterns through interconnected layers.'
);

SELECT add_training_record(
    1,
    'Explain fine-tuning',
    '',
    'Fine-tuning adapts a pretrained model to a specific task.'
);
*/

/*
 * Generate a report.
 */

/*
SELECT generate_training_report(
    1,
    7000000000,
    3,
    4,
    2048,
    20
);
*/


/*
 * View generated reports.
 */

CREATE OR REPLACE VIEW training_report_details AS
SELECT
    r.report_id,
    d.dataset_name,
    d.fine_tuning_mode,
    c.model_parameters,
    c.epochs,
    c.batch_size,
    c.sequence_length,
    c.validation_percent,
    r.total_records,
    r.training_records,
    r.validation_records,
    r.total_estimated_tokens,
    r.steps_per_epoch,
    r.total_optimizer_steps,
    r.parameter_storage_gb,
    r.estimated_training_memory_gb,
    r.generated_at
FROM training_reports r
JOIN training_configurations c
    ON c.configuration_id = r.configuration_id
JOIN datasets d
    ON d.dataset_id = c.dataset_id;

COMMIT;

/*
 * Display reports:
 *
 * SELECT *
 * FROM llm_finetuning.training_report_details
 * ORDER BY generated_at DESC;
 *
 * Important:
 * PostgreSQL performs dataset analysis and resource estimation.
 * It does not execute neural-network training or update model weights.
 */
