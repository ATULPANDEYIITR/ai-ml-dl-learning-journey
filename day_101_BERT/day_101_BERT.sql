-- ============================================================
-- BERT: BIDIRECTIONAL ENCODER AND MLM PRETRAINING DATABASE
-- PostgreSQL 15+
--
-- Models:
--   1. Corpora and documents
--   2. Token vocabularies
--   3. Tokenized sequences
--   4. Masked language modeling examples
--   5. BERT architecture configurations
--   6. Pretraining runs
--   7. Training batches and MLM predictions
--   8. Evaluation metrics
--   9. Dataset validation and governance
--
-- The database records training data and experiment metadata.
-- It does not execute transformer tensor operations.
-- ============================================================

BEGIN;

CREATE SCHEMA IF NOT EXISTS bert_lab;

SET search_path TO bert_lab, public;


-- ============================================================
-- 1. Enumerated domain states
-- ============================================================

CREATE TYPE corpus_status AS ENUM (
    'DRAFT',
    'VALIDATED',
    'APPROVED',
    'ACTIVE',
    'ARCHIVED'
);

CREATE TYPE document_status AS ENUM (
    'PENDING',
    'VALIDATED',
    'REJECTED',
    'PROCESSED'
);

CREATE TYPE pretraining_status AS ENUM (
    'CREATED',
    'VALIDATING',
    'RUNNING',
    'COMPLETED',
    'FAILED',
    'CANCELLED'
);

CREATE TYPE masking_action AS ENUM (
    'MASK',
    'RANDOM_REPLACEMENT',
    'UNCHANGED'
);

CREATE TYPE evaluation_type AS ENUM (
    'TRAINING',
    'VALIDATION',
    'TEST'
);


-- ============================================================
-- 2. Corpora
-- ============================================================

CREATE TABLE corpora (
    corpus_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    corpus_name VARCHAR(200) NOT NULL UNIQUE,

    description TEXT,

    source_description TEXT NOT NULL,

    language_code VARCHAR(15) NOT NULL DEFAULT 'en',

    status corpus_status NOT NULL DEFAULT 'DRAFT',

    document_count INTEGER NOT NULL DEFAULT 0,

    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    approved_at TIMESTAMPTZ,

    CHECK (document_count >= 0),

    CHECK (
        approved_at IS NULL OR
        approved_at >= created_at
    )
);


-- ============================================================
-- 3. Corpus documents
-- ============================================================

CREATE TABLE documents (
    document_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    corpus_id BIGINT NOT NULL REFERENCES corpora(corpus_id),

    external_document_key VARCHAR(255) NOT NULL,

    content TEXT NOT NULL,

    content_hash VARCHAR(64) NOT NULL,

    token_count INTEGER,

    status document_status NOT NULL DEFAULT 'PENDING',

    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    processed_at TIMESTAMPTZ,

    UNIQUE (corpus_id, external_document_key),

    UNIQUE (corpus_id, content_hash),

    CHECK (LENGTH(TRIM(content)) > 0),

    CHECK (token_count IS NULL OR token_count >= 0),

    CHECK (
        processed_at IS NULL OR
        processed_at >= created_at
    )
);

CREATE INDEX idx_documents_corpus_status
ON documents(corpus_id, status);

CREATE INDEX idx_documents_hash
ON documents(content_hash);


-- ============================================================
-- 4. BERT vocabulary
-- ============================================================

CREATE TABLE vocabularies (
    vocabulary_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    vocabulary_name VARCHAR(150) NOT NULL,

    version VARCHAR(40) NOT NULL,

    vocabulary_size INTEGER NOT NULL,

    tokenizer_type VARCHAR(40) NOT NULL,

    lowercase_enabled BOOLEAN NOT NULL DEFAULT TRUE,

    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    UNIQUE(vocabulary_name, version),

    CHECK (vocabulary_size >= 5),

    CHECK (
        tokenizer_type IN (
            'WORDPIECE',
            'BPE',
            'UNIGRAM',
            'CUSTOM'
        )
    )
);


CREATE TABLE vocabulary_tokens (
    vocabulary_id BIGINT NOT NULL
        REFERENCES vocabularies(vocabulary_id),

    token_id INTEGER NOT NULL,

    token_text VARCHAR(200) NOT NULL,

    is_special BOOLEAN NOT NULL DEFAULT FALSE,

    PRIMARY KEY(vocabulary_id, token_id),

    UNIQUE(vocabulary_id, token_text),

    CHECK (token_id >= 0),

    CHECK (LENGTH(token_text) > 0)
);


-- Required BERT special-token IDs are recorded explicitly.
CREATE TABLE vocabulary_special_tokens (
    vocabulary_id BIGINT NOT NULL
        REFERENCES vocabularies(vocabulary_id),

    token_role VARCHAR(20) NOT NULL,

    token_id INTEGER NOT NULL,

    PRIMARY KEY(vocabulary_id, token_role),

    FOREIGN KEY(vocabulary_id, token_id)
        REFERENCES vocabulary_tokens(vocabulary_id, token_id),

    CHECK (
        token_role IN (
            'PAD',
            'UNK',
            'CLS',
            'SEP',
            'MASK'
        )
    )
);


-- ============================================================
-- 5. Tokenized documents
-- ============================================================

CREATE TABLE tokenized_sequences (
    sequence_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    document_id BIGINT NOT NULL
        REFERENCES documents(document_id),

    vocabulary_id BIGINT NOT NULL
        REFERENCES vocabularies(vocabulary_id),

    sequence_number INTEGER NOT NULL,

    input_ids INTEGER[] NOT NULL,

    attention_mask SMALLINT[] NOT NULL,

    sequence_length INTEGER NOT NULL,

    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    UNIQUE(document_id, vocabulary_id, sequence_number),

    CHECK (sequence_number >= 0),

    CHECK (sequence_length > 0),

    CHECK (
        CARDINALITY(input_ids) = sequence_length
    ),

    CHECK (
        CARDINALITY(attention_mask) = sequence_length
    )
);

CREATE INDEX idx_sequences_document
ON tokenized_sequences(document_id);

CREATE INDEX idx_sequences_vocabulary
ON tokenized_sequences(vocabulary_id);


-- ============================================================
-- 6. BERT architecture configurations
-- ============================================================

CREATE TABLE model_configurations (
    model_config_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    model_name VARCHAR(100) NOT NULL,

    model_version VARCHAR(50) NOT NULL,

    architecture VARCHAR(50) NOT NULL DEFAULT 'BERT',

    vocabulary_id BIGINT NOT NULL
        REFERENCES vocabularies(vocabulary_id),

    hidden_size INTEGER NOT NULL,

    attention_heads INTEGER NOT NULL,

    encoder_layers INTEGER NOT NULL,

    intermediate_size INTEGER NOT NULL,

    maximum_positions INTEGER NOT NULL,

    dropout_probability NUMERIC(5,4) NOT NULL DEFAULT 0.1,

    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    UNIQUE(model_name, model_version),

    CHECK (architecture = 'BERT'),

    CHECK (hidden_size > 0),

    CHECK (attention_heads > 0),

    CHECK (hidden_size % attention_heads = 0),

    CHECK (encoder_layers > 0),

    CHECK (intermediate_size >= hidden_size),

    CHECK (maximum_positions > 0),

    CHECK (
        dropout_probability >= 0 AND
        dropout_probability < 1
    )
);


-- ============================================================
-- 7. Pretraining experiments
-- ============================================================

CREATE TABLE pretraining_runs (
    run_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    run_name VARCHAR(150) NOT NULL UNIQUE,

    corpus_id BIGINT NOT NULL
        REFERENCES corpora(corpus_id),

    model_config_id BIGINT NOT NULL
        REFERENCES model_configurations(model_config_id),

    status pretraining_status NOT NULL DEFAULT 'CREATED',

    masking_probability NUMERIC(5,4) NOT NULL DEFAULT 0.15,

    replacement_mask_probability NUMERIC(5,4)
        NOT NULL DEFAULT 0.80,

    replacement_random_probability NUMERIC(5,4)
        NOT NULL DEFAULT 0.10,

    replacement_unchanged_probability NUMERIC(5,4)
        NOT NULL DEFAULT 0.10,

    learning_rate NUMERIC(12,10) NOT NULL DEFAULT 0.0001,

    batch_size INTEGER NOT NULL DEFAULT 32,

    epoch_count INTEGER NOT NULL DEFAULT 1,

    random_seed INTEGER NOT NULL DEFAULT 42,

    started_at TIMESTAMPTZ,

    completed_at TIMESTAMPTZ,

    failure_reason TEXT,

    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    CHECK (
        masking_probability > 0 AND
        masking_probability <= 1
    ),

    CHECK (
        replacement_mask_probability >= 0 AND
        replacement_random_probability >= 0 AND
        replacement_unchanged_probability >= 0
    ),

    CHECK (
        replacement_mask_probability +
        replacement_random_probability +
        replacement_unchanged_probability = 1
    ),

    CHECK (learning_rate > 0),

    CHECK (batch_size > 0),

    CHECK (epoch_count > 0),

    CHECK (
        completed_at IS NULL OR
        completed_at >= started_at
    )
);

CREATE INDEX idx_runs_status_created
ON pretraining_runs(status, created_at DESC);

CREATE INDEX idx_runs_corpus
ON pretraining_runs(corpus_id);


-- ============================================================
-- 8. Masked language modeling examples
-- ============================================================

CREATE TABLE mlm_examples (
    mlm_example_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    run_id BIGINT NOT NULL
        REFERENCES pretraining_runs(run_id),

    sequence_id BIGINT NOT NULL
        REFERENCES tokenized_sequences(sequence_id),

    epoch_number INTEGER NOT NULL,

    batch_number INTEGER NOT NULL,

    masked_input_ids INTEGER[] NOT NULL,

    target_labels INTEGER[] NOT NULL,

    masked_positions INTEGER[] NOT NULL,

    masked_token_count INTEGER NOT NULL,

    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    UNIQUE(run_id, sequence_id, epoch_number),

    CHECK (epoch_number > 0),

    CHECK (batch_number > 0),

    CHECK (masked_token_count > 0),

    CHECK (
        CARDINALITY(masked_input_ids) =
        CARDINALITY(target_labels)
    ),

    CHECK (
        CARDINALITY(masked_positions) =
        masked_token_count
    )
);

CREATE INDEX idx_mlm_run_batch
ON mlm_examples(run_id, epoch_number, batch_number);


-- ============================================================
-- 9. Individual masking decisions
-- ============================================================

CREATE TABLE masking_decisions (
    decision_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    mlm_example_id BIGINT NOT NULL
        REFERENCES mlm_examples(mlm_example_id)
        ON DELETE CASCADE,

    position_index INTEGER NOT NULL,

    original_token_id INTEGER NOT NULL,

    resulting_token_id INTEGER NOT NULL,

    action masking_action NOT NULL,

    UNIQUE(mlm_example_id, position_index),

    CHECK (position_index >= 0),

    CHECK (original_token_id >= 0),

    CHECK (resulting_token_id >= 0)
);

CREATE INDEX idx_masking_example
ON masking_decisions(mlm_example_id);


-- ============================================================
-- 10. Training batch metrics
-- ============================================================

CREATE TABLE training_metrics (
    metric_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    run_id BIGINT NOT NULL
        REFERENCES pretraining_runs(run_id),

    epoch_number INTEGER NOT NULL,

    batch_number INTEGER NOT NULL,

    step_number BIGINT NOT NULL,

    training_loss NUMERIC(14,8) NOT NULL,

    learning_rate NUMERIC(12,10) NOT NULL,

    masked_token_count INTEGER NOT NULL,

    gradient_norm NUMERIC(14,8),

    recorded_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    UNIQUE(run_id, step_number),

    CHECK (epoch_number > 0),

    CHECK (batch_number > 0),

    CHECK (step_number > 0),

    CHECK (training_loss >= 0),

    CHECK (learning_rate > 0),

    CHECK (masked_token_count > 0),

    CHECK (
        gradient_norm IS NULL OR gradient_norm >= 0
    )
);

CREATE INDEX idx_training_metrics_run_step
ON training_metrics(run_id, step_number);


-- ============================================================
-- 11. Evaluation results
-- ============================================================

CREATE TABLE evaluation_results (
    evaluation_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    run_id BIGINT NOT NULL
        REFERENCES pretraining_runs(run_id),

    evaluation_type evaluation_type NOT NULL,

    epoch_number INTEGER NOT NULL,

    mlm_loss NUMERIC(14,8) NOT NULL,

    masked_token_accuracy NUMERIC(8,6) NOT NULL,

    evaluated_tokens BIGINT NOT NULL,

    perplexity NUMERIC(18,8),

    evaluated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    UNIQUE(run_id, evaluation_type, epoch_number),

    CHECK (epoch_number > 0),

    CHECK (mlm_loss >= 0),

    CHECK (
        masked_token_accuracy >= 0 AND
        masked_token_accuracy <= 1
    ),

    CHECK (evaluated_tokens > 0),

    CHECK (
        perplexity IS NULL OR perplexity >= 1
    )
);

CREATE INDEX idx_evaluation_run_type
ON evaluation_results(run_id, evaluation_type);


-- ============================================================
-- 12. Dataset governance and validation
-- ============================================================

CREATE TABLE dataset_validation_events (
    validation_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    corpus_id BIGINT NOT NULL
        REFERENCES corpora(corpus_id),

    validation_rule VARCHAR(100) NOT NULL,

    passed BOOLEAN NOT NULL,

    failure_count INTEGER NOT NULL DEFAULT 0,

    details JSONB NOT NULL DEFAULT '{}'::jsonb,

    validated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    CHECK (failure_count >= 0),

    CHECK (
        passed = (failure_count = 0)
    )
);

CREATE INDEX idx_dataset_validation
ON dataset_validation_events(corpus_id, validated_at DESC);


-- ============================================================
-- 13. Document counter trigger
-- ============================================================

CREATE OR REPLACE FUNCTION update_document_count()
RETURNS TRIGGER
LANGUAGE plpgsql
AS $$
BEGIN
    IF TG_OP = 'INSERT' THEN
        UPDATE corpora
        SET document_count = document_count + 1
        WHERE corpus_id = NEW.corpus_id;

        RETURN NEW;

    ELSIF TG_OP = 'DELETE' THEN
        UPDATE corpora
        SET document_count = document_count - 1
        WHERE corpus_id = OLD.corpus_id;

        RETURN OLD;

    ELSIF TG_OP = 'UPDATE' THEN
        IF NEW.corpus_id <> OLD.corpus_id THEN
            UPDATE corpora
            SET document_count = document_count - 1
            WHERE corpus_id = OLD.corpus_id;

            UPDATE corpora
            SET document_count = document_count + 1
            WHERE corpus_id = NEW.corpus_id;
        END IF;

        RETURN NEW;
    END IF;

    RETURN NULL;
END;
$$;


CREATE TRIGGER trg_document_count
AFTER INSERT OR UPDATE OF corpus_id OR DELETE
ON documents
FOR EACH ROW
EXECUTE FUNCTION update_document_count();


-- ============================================================
-- 14. Pretraining state-transition enforcement
-- ============================================================

CREATE OR REPLACE FUNCTION enforce_pretraining_transition()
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
            AND NEW.status IN ('RUNNING', 'FAILED', 'CANCELLED'))

        OR

        (OLD.status = 'RUNNING'
            AND NEW.status IN ('COMPLETED', 'FAILED', 'CANCELLED'))
    ) THEN
        RAISE EXCEPTION
            'Invalid pretraining transition: % -> %',
            OLD.status,
            NEW.status;
    END IF;

    IF NEW.status = 'RUNNING' AND NEW.started_at IS NULL THEN
        NEW.started_at = NOW();
    END IF;

    IF NEW.status IN ('COMPLETED', 'FAILED', 'CANCELLED') THEN
        NEW.completed_at = COALESCE(NEW.completed_at, NOW());
    END IF;

    IF NEW.status = 'FAILED'
       AND NULLIF(TRIM(NEW.failure_reason), '') IS NULL THEN
        RAISE EXCEPTION
            'Failure reason is required.';
    END IF;

    RETURN NEW;
END;
$$;


CREATE TRIGGER trg_pretraining_transition
BEFORE UPDATE OF status
ON pretraining_runs
FOR EACH ROW
EXECUTE FUNCTION enforce_pretraining_transition();


-- ============================================================
-- 15. Masked target validation
-- ============================================================

CREATE OR REPLACE FUNCTION validate_mlm_example()
RETURNS TRIGGER
LANGUAGE plpgsql
AS $$
DECLARE
    actual_count INTEGER;
BEGIN
    IF CARDINALITY(NEW.masked_positions) <>
       NEW.masked_token_count THEN
        RAISE EXCEPTION
            'Masked positions count does not match masked token count.';
    END IF;

    SELECT COUNT(DISTINCT position)
    INTO actual_count
    FROM UNNEST(NEW.masked_positions) AS position;

    IF actual_count <> NEW.masked_token_count THEN
        RAISE EXCEPTION
            'Duplicate masked positions are not permitted.';
    END IF;

    IF EXISTS (
        SELECT 1
        FROM UNNEST(NEW.masked_positions) AS position
        WHERE position < 1
           OR position > CARDINALITY(NEW.masked_input_ids)
    ) THEN
        RAISE EXCEPTION
            'Masked position outside sequence boundaries.';
    END IF;

    RETURN NEW;
END;
$$;


CREATE TRIGGER trg_validate_mlm_example
BEFORE INSERT OR UPDATE
ON mlm_examples
FOR EACH ROW
EXECUTE FUNCTION validate_mlm_example();


-- ============================================================
-- 16. Dataset validation function
-- ============================================================

CREATE OR REPLACE FUNCTION validate_corpus(
    p_corpus_id BIGINT
)
RETURNS TABLE (
    total_documents BIGINT,
    valid_documents BIGINT,
    rejected_documents BIGINT,
    eligible BOOLEAN
)
LANGUAGE sql
STABLE
AS $$
    SELECT
        COUNT(*) AS total_documents,

        COUNT(*) FILTER (
            WHERE status IN ('VALIDATED', 'PROCESSED')
        ) AS valid_documents,

        COUNT(*) FILTER (
            WHERE status = 'REJECTED'
        ) AS rejected_documents,

        (
            COUNT(*) > 0
            AND COUNT(*) FILTER (
                WHERE status IN ('VALIDATED', 'PROCESSED')
            ) = COUNT(*)
        ) AS eligible

    FROM documents
    WHERE corpus_id = p_corpus_id;
$$;


-- ============================================================
-- 17. Masked token prediction retrieval
-- ============================================================

CREATE OR REPLACE VIEW v_masked_token_audit AS
SELECT
    me.run_id,
    me.mlm_example_id,
    md.position_index,
    md.original_token_id,
    md.resulting_token_id,
    md.action,
    me.epoch_number,
    me.batch_number
FROM mlm_examples me
JOIN masking_decisions md
    ON md.mlm_example_id = me.mlm_example_id;


-- ============================================================
-- 18. Experiment performance view
-- ============================================================

CREATE OR REPLACE VIEW v_pretraining_performance AS
SELECT
    r.run_id,
    r.run_name,
    r.status,
    c.corpus_name,
    mc.model_name,
    mc.hidden_size,
    mc.attention_heads,
    mc.encoder_layers,

    COUNT(DISTINCT tm.step_number) AS training_steps,

    AVG(tm.training_loss) AS average_training_loss,

    MAX(tm.training_loss) AS maximum_training_loss,

    AVG(er.masked_token_accuracy)
        FILTER (
            WHERE er.evaluation_type = 'VALIDATION'
        ) AS validation_accuracy,

    AVG(er.mlm_loss)
        FILTER (
            WHERE er.evaluation_type = 'VALIDATION'
        ) AS validation_loss

FROM pretraining_runs r

JOIN corpora c
    ON c.corpus_id = r.corpus_id

JOIN model_configurations mc
    ON mc.model_config_id = r.model_config_id

LEFT JOIN training_metrics tm
    ON tm.run_id = r.run_id

LEFT JOIN evaluation_results er
    ON er.run_id = r.run_id

GROUP BY
    r.run_id,
    r.run_name,
    r.status,
    c.corpus_name,
    mc.model_name,
    mc.hidden_size,
    mc.attention_heads,
    mc.encoder_layers;


-- ============================================================
-- 19. Experiment eligibility function
-- ============================================================

CREATE OR REPLACE FUNCTION pretraining_eligibility(
    p_run_id BIGINT
)
RETURNS TABLE (
    run_id BIGINT,
    eligible BOOLEAN,
    reason TEXT
)
LANGUAGE plpgsql
STABLE
AS $$
DECLARE
    current_status pretraining_status;
    current_corpus BIGINT;
    current_vocabulary BIGINT;
    current_model_vocabulary BIGINT;
    valid_count BIGINT;
    total_count BIGINT;
BEGIN
    SELECT
        r.status,
        r.corpus_id,
        mc.vocabulary_id
    INTO
        current_status,
        current_corpus,
        current_model_vocabulary
    FROM pretraining_runs r
    JOIN model_configurations mc
        ON mc.model_config_id = r.model_config_id
    WHERE r.run_id = p_run_id;

    IF NOT FOUND THEN
        RETURN QUERY
        SELECT p_run_id, FALSE, 'Run does not exist'::TEXT;
        RETURN;
    END IF;

    IF current_status NOT IN ('CREATED', 'VALIDATING') THEN
        RETURN QUERY
        SELECT
            p_run_id,
            FALSE,
            'Run is not in an eligible preparation state'::TEXT;
        RETURN;
    END IF;

    SELECT COUNT(*)
    INTO total_count
    FROM documents
    WHERE corpus_id = current_corpus;

    SELECT COUNT(*)
    INTO valid_count
    FROM documents
    WHERE corpus_id = current_corpus
      AND status IN ('VALIDATED', 'PROCESSED');

    IF total_count = 0 OR total_count <> valid_count THEN
        RETURN QUERY
        SELECT
            p_run_id,
            FALSE,
            'Corpus contains missing or unvalidated documents'::TEXT;
        RETURN;
    END IF;

    SELECT v.vocabulary_id
    INTO current_vocabulary
    FROM model_configurations mc
    JOIN vocabularies v
        ON v.vocabulary_id = mc.vocabulary_id
    WHERE mc.model_config_id = (
        SELECT model_config_id
        FROM pretraining_runs
        WHERE pretraining_runs.run_id = p_run_id
    );

    IF current_vocabulary IS DISTINCT FROM current_model_vocabulary THEN
        RETURN QUERY
        SELECT
            p_run_id,
            FALSE,
            'Vocabulary configuration mismatch'::TEXT;
        RETURN;
    END IF;

    RETURN QUERY
    SELECT p_run_id, TRUE, 'Eligible for pretraining'::TEXT;
END;
$$;


-- ============================================================
-- 20. Seed corpus
-- ============================================================

INSERT INTO corpora (
    corpus_name,
    description,
    source_description,
    language_code,
    status
)
VALUES (
    'bert_foundation_corpus',
    'Small educational corpus for BERT pretraining experiments.',
    'Locally authored example sentences.',
    'en',
    'VALIDATED'
);


INSERT INTO documents (
    corpus_id,
    external_document_key,
    content,
    content_hash,
    token_count,
    status
)
SELECT
    c.corpus_id,
    sample.document_key,
    sample.content,
    sample.content_hash,
    sample.token_count,
    sample.status
FROM corpora c
CROSS JOIN (
    VALUES
    (
        'DOC-001',
        'BERT learns contextual language representations.',
        'a100000000000000000000000000000000000000000000000000000000000001',
        6,
        'VALIDATED'::document_status
    ),
    (
        'DOC-002',
        'Transformers use bidirectional self attention.',
        'a200000000000000000000000000000000000000000000000000000000000002',
        6,
        'VALIDATED'::document_status
    ),
    (
        'DOC-003',
        'Masked language modeling predicts missing tokens.',
        'a300000000000000000000000000000000000000000000000000000000000003',
        7,
        'VALIDATED'::document_status
    ),
    (
        'DOC-004',
        'Language models learn from large text collections.',
        'a400000000000000000000000000000000000000000000000000000000000004',
        8,
        'VALIDATED'::document_status
    ),
    (
        'DOC-005',
        'Attention connects words across a sequence.',
        'a500000000000000000000000000000000000000000000000000000000000005',
        7,
        'VALIDATED'::document_status
    ),
    (
        'DOC-006',
        'BERT uses transformer encoder layers.',
        'a600000000000000000000000000000000000000000000000000000000000006',
        6,
        'VALIDATED'::document_status
    ),
    (
        'DOC-007',
        'This rejected record contains invalid training data.',
        'a700000000000000000000000000000000000000000000000000000000000007',
        8,
        'REJECTED'::document_status
    )
) AS sample(
    document_key,
    content,
    content_hash,
    token_count,
    status
)
WHERE c.corpus_name = 'bert_foundation_corpus';


-- ============================================================
-- 21. Seed vocabulary
-- ============================================================

INSERT INTO vocabularies (
    vocabulary_name,
    version,
    vocabulary_size,
    tokenizer_type,
    lowercase_enabled
)
VALUES (
    'bert_educational_wordpiece',
    '1.0',
    64,
    'WORDPIECE',
    TRUE
);


INSERT INTO vocabulary_tokens (
    vocabulary_id,
    token_id,
    token_text,
    is_special
)
SELECT
    v.vocabulary_id,
    token.token_id,
    token.token_text,
    token.token_id < 5
FROM vocabularies v
CROSS JOIN (
    VALUES
    (0, '[PAD]'),
    (1, '[UNK]'),
    (2, '[CLS]'),
    (3, '[SEP]'),
    (4, '[MASK]'),
    (5, 'bert'),
    (6, 'learns'),
    (7, 'contextual'),
    (8, 'language'),
    (9, 'representations'),
    (10, 'transformers'),
    (11, 'use'),
    (12, 'bidirectional'),
    (13, 'self'),
    (14, 'attention'),
    (15, 'masked'),
    (16, 'modeling'),
    (17, 'predicts'),
    (18, 'missing'),
    (19, 'tokens'),
    (20, 'models'),
    (21, 'from'),
    (22, 'large'),
    (23, 'text'),
    (24, 'collections'),
    (25, 'connects'),
    (26, 'words'),
    (27, 'across'),
    (28, 'a'),
    (29, 'sequence'),
    (30, 'transformer'),
    (31, 'encoder'),
    (32, 'layers'),
    (33, '.')
) AS token(token_id, token_text)
WHERE v.vocabulary_name = 'bert_educational_wordpiece';


INSERT INTO vocabulary_special_tokens (
    vocabulary_id,
    token_role,
    token_id
)
SELECT
    v.vocabulary_id,
    mapping.token_role,
    mapping.token_id
FROM vocabularies v
CROSS JOIN (
    VALUES
    ('PAD', 0),
    ('UNK', 1),
    ('CLS', 2),
    ('SEP', 3),
    ('MASK', 4)
) AS mapping(token_role, token_id)
WHERE v.vocabulary_name = 'bert_educational_wordpiece';


-- ============================================================
-- 22. Seed architecture
-- ============================================================

INSERT INTO model_configurations (
    model_name,
    model_version,
    architecture,
    vocabulary_id,
    hidden_size,
    attention_heads,
    encoder_layers,
    intermediate_size,
    maximum_positions,
    dropout_probability
)
SELECT
    'BERT-EDUCATIONAL',
    '1.0',
    'BERT',
    vocabulary_id,
    32,
    4,
    2,
    64,
    32,
    0.1
FROM vocabularies
WHERE vocabulary_name = 'bert_educational_wordpiece';


-- ============================================================
-- 23. Seed pretraining runs
-- ============================================================

INSERT INTO pretraining_runs (
    run_name,
    corpus_id,
    model_config_id,
    status,
    masking_probability,
    batch_size,
    epoch_count,
    random_seed
)
SELECT
    'bert-baseline-run',
    c.corpus_id,
    mc.model_config_id,
    'CREATED',
    0.15,
    2,
    3,
    42
FROM corpora c
CROSS JOIN model_configurations mc
WHERE c.corpus_name = 'bert_foundation_corpus'
  AND mc.model_name = 'BERT-EDUCATIONAL';


INSERT INTO pretraining_runs (
    run_name,
    corpus_id,
    model_config_id,
    status,
    masking_probability,
    batch_size,
    epoch_count,
    random_seed
)
SELECT
    'bert-failed-data-validation',
    c.corpus_id,
    mc.model_config_id,
    'CREATED',
    0.15,
    2,
    3,
    43
FROM corpora c
CROSS JOIN model_configurations mc
WHERE c.corpus_name = 'bert_foundation_corpus'
  AND mc.model_name = 'BERT-EDUCATIONAL';


-- ============================================================
-- 24. Validation examples
-- ============================================================

INSERT INTO dataset_validation_events (
    corpus_id,
    validation_rule,
    passed,
    failure_count,
    details
)
SELECT
    corpus_id,
    'NON_EMPTY_DOCUMENTS',
    TRUE,
    0,
    '{"rule":"documents must contain text"}'::jsonb
FROM corpora
WHERE corpus_name = 'bert_foundation_corpus';


INSERT INTO dataset_validation_events (
    corpus_id,
    validation_rule,
    passed,
    failure_count,
    details
)
SELECT
    corpus_id,
    'REJECTED_DOCUMENT_AUDIT',
    FALSE,
    1,
    '{"rejected_document":"DOC-007"}'::jsonb
FROM corpora
WHERE corpus_name = 'bert_foundation_corpus';


-- ============================================================
-- 25. Validation and retrieval queries
-- ============================================================

-- Corpus inventory.
SELECT
    corpus_name,
    status,
    document_count,
    created_at
FROM corpora
ORDER BY corpus_id;


-- Document status distribution.
SELECT
    corpus_id,
    status,
    COUNT(*) AS document_count
FROM documents
GROUP BY corpus_id, status
ORDER BY corpus_id, status;


-- Eligibility evaluation.
SELECT *
FROM validate_corpus(
    (
        SELECT corpus_id
        FROM corpora
        WHERE corpus_name = 'bert_foundation_corpus'
    )
);


-- Pretraining eligibility.
SELECT *
FROM pretraining_eligibility(
    (
        SELECT run_id
        FROM pretraining_runs
        WHERE run_name = 'bert-baseline-run'
    )
);


-- ============================================================
-- 26. Token sequence sample
-- ============================================================

INSERT INTO tokenized_sequences (
    document_id,
    vocabulary_id,
    sequence_number,
    input_ids,
    attention_mask,
    sequence_length
)
SELECT
    d.document_id,
    v.vocabulary_id,
    1,
    ARRAY[2, 5, 6, 7, 8, 9, 33, 3],
    ARRAY[1, 1, 1, 1, 1, 1, 1, 1]::SMALLINT[],
    8
FROM documents d
JOIN corpora c
    ON c.corpus_id = d.corpus_id
JOIN vocabularies v
    ON v.vocabulary_name = 'bert_educational_wordpiece'
WHERE d.external_document_key = 'DOC-001'
  AND d.status = 'VALIDATED';


-- ============================================================
-- 27. MLM example
-- ============================================================

INSERT INTO mlm_examples (
    run_id,
    sequence_id,
    epoch_number,
    batch_number,
    masked_input_ids,
    target_labels,
    masked_positions,
    masked_token_count
)
SELECT
    r.run_id,
    s.sequence_id,
    1,
    1,
    ARRAY[2, 5, 4, 7, 8, 9, 33, 3],
    ARRAY[-100, -100, 6, -100, -100, -100, -100, -100],
    ARRAY[3],
    1
FROM pretraining_runs r
JOIN tokenized_sequences s
    ON s.sequence_number = 1
WHERE r.run_name = 'bert-baseline-run';


INSERT INTO masking_decisions (
    mlm_example_id,
    position_index,
    original_token_id,
    resulting_token_id,
    action
)
SELECT
    mlm_example_id,
    3,
    6,
    4,
    'MASK'
FROM mlm_examples
WHERE epoch_number = 1
  AND batch_number = 1;


-- ============================================================
-- 28. Workflow processing
-- ============================================================

-- A rejected document prevents eligibility.
-- The following transition is valid.
UPDATE pretraining_runs
SET status = 'VALIDATING'
WHERE run_name = 'bert-baseline-run';


-- This transition is intentionally not executed because
-- the sample corpus contains a rejected document.
-- Eligibility can be checked before activating a run.

SELECT *
FROM pretraining_eligibility(
    (
        SELECT run_id
        FROM pretraining_runs
        WHERE run_name = 'bert-baseline-run'
    )
);


-- ============================================================
-- 29. Training and evaluation sample metrics
-- ============================================================

INSERT INTO training_metrics (
    run_id,
    epoch_number,
    batch_number,
    step_number,
    training_loss,
    learning_rate,
    masked_token_count,
    gradient_norm
)
SELECT
    run_id,
    1,
    1,
    1,
    2.34100000,
    0.0001000000,
    24,
    0.82300000
FROM pretraining_runs
WHERE run_name = 'bert-baseline-run';


INSERT INTO evaluation_results (
    run_id,
    evaluation_type,
    epoch_number,
    mlm_loss,
    masked_token_accuracy,
    evaluated_tokens,
    perplexity
)
SELECT
    run_id,
    'VALIDATION',
    1,
    2.41000000,
    0.420000,
    120,
    11.13200000
FROM pretraining_runs
WHERE run_name = 'bert-baseline-run';


-- ============================================================
-- 30. Reporting
-- ============================================================

-- Experiment performance.
SELECT *
FROM v_pretraining_performance
ORDER BY run_id;


-- Masking strategy distribution.
SELECT
    action,
    COUNT(*) AS decisions,
    ROUND(
        100.0 * COUNT(*) /
        NULLIF(SUM(COUNT(*)) OVER (), 0),
        2
    ) AS percentage
FROM masking_decisions
GROUP BY action
ORDER BY action;


-- Epoch-level loss.
SELECT
    run_id,
    epoch_number,
    AVG(training_loss) AS average_loss,
    MIN(training_loss) AS minimum_loss,
    MAX(training_loss) AS maximum_loss,
    SUM(masked_token_count) AS masked_tokens
FROM training_metrics
GROUP BY run_id, epoch_number
ORDER BY run_id, epoch_number;


-- Validation performance.
SELECT
    r.run_name,
    er.epoch_number,
    er.mlm_loss,
    er.masked_token_accuracy,
    er.perplexity
FROM evaluation_results er
JOIN pretraining_runs r
    ON r.run_id = er.run_id
WHERE er.evaluation_type = 'VALIDATION'
ORDER BY r.run_name, er.epoch_number;


-- ============================================================
-- 31. CTE-based corpus quality analysis
-- ============================================================

WITH document_quality AS (
    SELECT
        corpus_id,
        COUNT(*) AS total_documents,

        COUNT(*) FILTER (
            WHERE status = 'VALIDATED'
        ) AS validated_documents,

        COUNT(*) FILTER (
            WHERE status = 'REJECTED'
        ) AS rejected_documents,

        AVG(token_count) AS average_tokens

    FROM documents
    GROUP BY corpus_id
),

quality_score AS (
    SELECT
        *,
        CASE
            WHEN total_documents = 0 THEN 0
            ELSE ROUND(
                100.0 * validated_documents /
                total_documents,
                2
            )
        END AS validation_percentage

    FROM document_quality
)

SELECT
    c.corpus_name,
    q.total_documents,
    q.validated_documents,
    q.rejected_documents,
    q.average_tokens,
    q.validation_percentage

FROM quality_score q
JOIN corpora c
    ON c.corpus_id = q.corpus_id;


-- ============================================================
-- 32. Atomic experiment transition
-- ============================================================

-- Demonstrates transaction-controlled state changes.
-- The baseline run cannot start because one document is rejected.

SAVEPOINT before_pretraining_start;

DO $$
DECLARE
    eligibility_result BOOLEAN;
BEGIN
    SELECT eligible
    INTO eligibility_result
    FROM pretraining_eligibility(
        (
            SELECT run_id
            FROM pretraining_runs
            WHERE run_name = 'bert-baseline-run'
        )
    );

    IF eligibility_result THEN
        UPDATE pretraining_runs
        SET status = 'RUNNING'
        WHERE run_name = 'bert-baseline-run';
    ELSE
        RAISE NOTICE
            'Pretraining blocked by dataset validation.';
    END IF;
END;
$$;

RELEASE SAVEPOINT before_pretraining_start;


-- ============================================================
-- 33. Demonstration of rejected status transition
-- ============================================================

-- The failed transition is caught inside a PL/pgSQL block,
-- leaving the surrounding transaction available.

DO $$
BEGIN
    BEGIN
        UPDATE pretraining_runs
        SET status = 'COMPLETED'
        WHERE run_name = 'bert-baseline-run';

    EXCEPTION
        WHEN OTHERS THEN
            RAISE NOTICE
                'Invalid state transition rejected: %',
                SQLERRM;
    END;
END;
$$;


-- ============================================================
-- 34. Database inventory
-- ============================================================

SELECT
    'corpora' AS entity,
    COUNT(*) AS records
FROM corpora

UNION ALL

SELECT 'documents', COUNT(*) FROM documents

UNION ALL

SELECT 'vocabularies', COUNT(*) FROM vocabularies

UNION ALL

SELECT 'vocabulary_tokens', COUNT(*) FROM vocabulary_tokens

UNION ALL

SELECT 'tokenized_sequences', COUNT(*) FROM tokenized_sequences

UNION ALL

SELECT 'model_configurations', COUNT(*) FROM model_configurations

UNION ALL

SELECT 'pretraining_runs', COUNT(*) FROM pretraining_runs

UNION ALL

SELECT 'mlm_examples', COUNT(*) FROM mlm_examples

UNION ALL

SELECT 'masking_decisions', COUNT(*) FROM masking_decisions

UNION ALL

SELECT 'training_metrics', COUNT(*) FROM training_metrics

UNION ALL

SELECT 'evaluation_results', COUNT(*) FROM evaluation_results

ORDER BY entity;


COMMIT;

-- ============================================================
-- END OF BERT DATABASE MODEL
-- ============================================================
