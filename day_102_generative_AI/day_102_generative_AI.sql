/*
===============================================================================
GENERATIVE AI: POSTGRESQL MODEL REGISTRY AND INFERENCE GOVERNANCE
===============================================================================

PostgreSQL 15+

Domain:
  - Generative and discriminative models
  - Foundation models
  - Large language models
  - Model versions and deployments
  - Inference requests
  - Prompt and response records
  - Token accounting
  - Model evaluation
  - Model capabilities
  - Safety policies
  - Prompt security events
  - Model governance and audit

The script is self-contained and creates its own schema.
Run using psql:

  psql -v ON_ERROR_STOP=1 -f generative_ai.sql

===============================================================================
*/

BEGIN;

CREATE SCHEMA IF NOT EXISTS generative_ai;

SET search_path TO generative_ai, public;

-- ============================================================================
-- 1. ENUMERATED DOMAIN TYPES
-- ============================================================================

CREATE TYPE model_paradigm AS ENUM (
    'generative',
    'discriminative'
);

CREATE TYPE model_family AS ENUM (
    'naive_bayes',
    'decision_tree',
    'transformer',
    'encoder',
    'decoder',
    'encoder_decoder',
    'large_language_model',
    'diffusion',
    'embedding_model'
);

CREATE TYPE model_task AS ENUM (
    'classification',
    'text_generation',
    'summarization',
    'question_answering',
    'embedding',
    'translation',
    'image_generation'
);

CREATE TYPE deployment_environment AS ENUM (
    'development',
    'staging',
    'production'
);

CREATE TYPE deployment_status AS ENUM (
    'pending',
    'active',
    'suspended',
    'retired'
);

CREATE TYPE inference_status AS ENUM (
    'received',
    'validating',
    'accepted',
    'running',
    'completed',
    'rejected',
    'failed'
);

CREATE TYPE safety_decision AS ENUM (
    'allow',
    'review',
    'block'
);

CREATE TYPE evaluation_metric AS ENUM (
    'accuracy',
    'precision',
    'recall',
    'f1',
    'perplexity',
    'bleu',
    'rouge',
    'latency_ms',
    'toxicity_rate',
    'hallucination_rate'
);

-- ============================================================================
-- 2. ORGANIZATIONS AND USERS
-- ============================================================================

CREATE TABLE organizations (
    organization_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    organization_name VARCHAR(160) NOT NULL UNIQUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,

    CHECK (length(trim(organization_name)) > 0)
);

CREATE TABLE platform_users (
    user_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    organization_id BIGINT NOT NULL
        REFERENCES organizations(organization_id),
    email VARCHAR(255) NOT NULL UNIQUE,
    display_name VARCHAR(150) NOT NULL,
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,

    CHECK (email ~* '^[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}$'),
    CHECK (length(trim(display_name)) > 0)
);

-- ============================================================================
-- 3. MODEL REGISTRY
-- ============================================================================

CREATE TABLE models (
    model_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    model_code VARCHAR(100) NOT NULL UNIQUE,
    model_name VARCHAR(200) NOT NULL,
    paradigm model_paradigm NOT NULL,
    family model_family NOT NULL,
    description TEXT NOT NULL,
    is_foundation_model BOOLEAN NOT NULL DEFAULT FALSE,
    is_open_weight BOOLEAN NOT NULL DEFAULT FALSE,
    parameter_count BIGINT,
    context_window INTEGER NOT NULL,
    maximum_output_tokens INTEGER NOT NULL,
    owner_organization_id BIGINT NOT NULL
        REFERENCES organizations(organization_id),
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,

    CHECK (length(trim(model_code)) > 0),
    CHECK (length(trim(model_name)) > 0),
    CHECK (context_window > 0),
    CHECK (maximum_output_tokens > 0),
    CHECK (maximum_output_tokens <= context_window),
    CHECK (parameter_count IS NULL OR parameter_count >= 0),

    CHECK (
        NOT is_foundation_model
        OR paradigm = 'generative'
        OR family IN ('encoder', 'embedding_model')
    )
);

CREATE TABLE model_versions (
    model_version_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    model_id BIGINT NOT NULL REFERENCES models(model_id),
    version_number VARCHAR(40) NOT NULL,
    artifact_checksum VARCHAR(128) NOT NULL,
    artifact_location TEXT NOT NULL,
    training_dataset_description TEXT,
    training_method VARCHAR(100),
    created_by BIGINT REFERENCES platform_users(user_id),
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,

    UNIQUE (model_id, version_number),
    UNIQUE (artifact_checksum),

    CHECK (artifact_checksum ~ '^[a-fA-F0-9]{64}$'),
    CHECK (length(trim(artifact_location)) > 0)
);

-- ============================================================================
-- 4. MODEL CAPABILITIES
-- ============================================================================

CREATE TABLE model_capabilities (
    capability_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    model_id BIGINT NOT NULL REFERENCES models(model_id),
    task model_task NOT NULL,
    is_enabled BOOLEAN NOT NULL DEFAULT TRUE,
    configuration JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,

    UNIQUE (model_id, task),

    CHECK (jsonb_typeof(configuration) = 'object')
);

CREATE INDEX idx_model_capabilities_task
    ON model_capabilities(task)
    WHERE is_enabled = TRUE;

CREATE INDEX idx_models_paradigm_family
    ON models(paradigm, family);

CREATE INDEX idx_models_foundation
    ON models(is_foundation_model)
    WHERE is_foundation_model = TRUE;

-- ============================================================================
-- 5. DEPLOYMENTS
-- ============================================================================

CREATE TABLE model_deployments (
    deployment_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    model_version_id BIGINT NOT NULL
        REFERENCES model_versions(model_version_id),
    environment deployment_environment NOT NULL,
    status deployment_status NOT NULL DEFAULT 'pending',
    endpoint_name VARCHAR(200) NOT NULL,
    deployment_region VARCHAR(100) NOT NULL,
    maximum_concurrent_requests INTEGER NOT NULL DEFAULT 10,
    deployed_at TIMESTAMPTZ,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,

    UNIQUE (endpoint_name, environment),

    CHECK (maximum_concurrent_requests > 0),
    CHECK (
        status <> 'active'
        OR deployed_at IS NOT NULL
    )
);

CREATE INDEX idx_active_deployments
    ON model_deployments(model_version_id, environment)
    WHERE status = 'active';

-- ============================================================================
-- 6. SAFETY POLICIES
-- ============================================================================

CREATE TABLE safety_policies (
    policy_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    policy_name VARCHAR(150) NOT NULL UNIQUE,
    maximum_input_characters INTEGER NOT NULL,
    maximum_input_tokens INTEGER NOT NULL,
    maximum_output_tokens INTEGER NOT NULL,
    block_prompt_injection BOOLEAN NOT NULL DEFAULT TRUE,
    require_production_deployment BOOLEAN NOT NULL DEFAULT TRUE,
    enabled BOOLEAN NOT NULL DEFAULT TRUE,
    policy_configuration JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,

    CHECK (maximum_input_characters > 0),
    CHECK (maximum_input_tokens > 0),
    CHECK (maximum_output_tokens > 0),
    CHECK (jsonb_typeof(policy_configuration) = 'object')
);

CREATE TABLE organization_model_policies (
    organization_id BIGINT NOT NULL
        REFERENCES organizations(organization_id),
    model_id BIGINT NOT NULL REFERENCES models(model_id),
    policy_id BIGINT NOT NULL REFERENCES safety_policies(policy_id),
    is_enabled BOOLEAN NOT NULL DEFAULT TRUE,

    PRIMARY KEY (organization_id, model_id)
);

-- ============================================================================
-- 7. INFERENCE REQUESTS
-- ============================================================================

CREATE TABLE inference_requests (
    request_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    organization_id BIGINT NOT NULL
        REFERENCES organizations(organization_id),
    requested_by BIGINT NOT NULL REFERENCES platform_users(user_id),
    model_id BIGINT NOT NULL REFERENCES models(model_id),
    deployment_id BIGINT REFERENCES model_deployments(deployment_id),
    task model_task NOT NULL,
    status inference_status NOT NULL DEFAULT 'received',
    input_tokens INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    requested_output_tokens INTEGER NOT NULL,
    temperature NUMERIC(4,3) NOT NULL DEFAULT 0.700,
    top_p NUMERIC(4,3) NOT NULL DEFAULT 1.000,
    latency_ms BIGINT,
    estimated_cost NUMERIC(18,8) NOT NULL DEFAULT 0,
    error_code VARCHAR(100),
    error_message TEXT,
    idempotency_key VARCHAR(150),
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    started_at TIMESTAMPTZ,
    completed_at TIMESTAMPTZ,

    UNIQUE (organization_id, idempotency_key),

    CHECK (input_tokens >= 0),
    CHECK (output_tokens >= 0),
    CHECK (requested_output_tokens > 0),
    CHECK (temperature >= 0 AND temperature <= 2),
    CHECK (top_p > 0 AND top_p <= 1),
    CHECK (latency_ms IS NULL OR latency_ms >= 0),
    CHECK (estimated_cost >= 0),
    CHECK (
        status <> 'completed'
        OR completed_at IS NOT NULL
    ),
    CHECK (
        status <> 'failed'
        OR error_message IS NOT NULL
    )
);

CREATE INDEX idx_inference_requests_organization_date
    ON inference_requests(organization_id, created_at DESC);

CREATE INDEX idx_inference_requests_model_status
    ON inference_requests(model_id, status, created_at DESC);

CREATE INDEX idx_inference_requests_running
    ON inference_requests(created_at)
    WHERE status IN ('accepted', 'running');

CREATE INDEX idx_inference_requests_idempotency
    ON inference_requests(organization_id, idempotency_key)
    WHERE idempotency_key IS NOT NULL;

-- ============================================================================
-- 8. PROMPTS AND RESPONSES
-- ============================================================================

CREATE TABLE inference_contents (
    request_id UUID PRIMARY KEY
        REFERENCES inference_requests(request_id) ON DELETE CASCADE,
    prompt_text TEXT NOT NULL,
    response_text TEXT,
    prompt_hash VARCHAR(64) NOT NULL,
    response_hash VARCHAR(64),
    prompt_metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    response_metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,

    CHECK (length(prompt_text) > 0),
    CHECK (prompt_hash ~ '^[a-fA-F0-9]{64}$'),
    CHECK (
        response_hash IS NULL
        OR response_hash ~ '^[a-fA-F0-9]{64}$'
    ),
    CHECK (jsonb_typeof(prompt_metadata) = 'object'),
    CHECK (jsonb_typeof(response_metadata) = 'object')
);

-- ============================================================================
-- 9. SAFETY EVALUATIONS
-- ============================================================================

CREATE TABLE safety_events (
    safety_event_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    request_id UUID NOT NULL
        REFERENCES inference_requests(request_id),
    policy_id BIGINT REFERENCES safety_policies(policy_id),
    decision safety_decision NOT NULL,
    detection_category VARCHAR(100) NOT NULL,
    confidence NUMERIC(5,4),
    explanation TEXT,
    detected_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,

    CHECK (
        confidence IS NULL
        OR confidence BETWEEN 0 AND 1
    )
);

CREATE INDEX idx_safety_events_decision_date
    ON safety_events(decision, detected_at DESC);

-- ============================================================================
-- 10. MODEL EVALUATION
-- ============================================================================

CREATE TABLE evaluation_runs (
    evaluation_run_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    model_version_id BIGINT NOT NULL
        REFERENCES model_versions(model_version_id),
    evaluation_name VARCHAR(200) NOT NULL,
    dataset_name VARCHAR(200) NOT NULL,
    dataset_version VARCHAR(100) NOT NULL,
    evaluation_type VARCHAR(100) NOT NULL,
    sample_count INTEGER NOT NULL,
    executed_by BIGINT REFERENCES platform_users(user_id),
    executed_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,

    CHECK (sample_count > 0),
    CHECK (jsonb_typeof(metadata) = 'object')
);

CREATE TABLE evaluation_metrics (
    metric_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    evaluation_run_id BIGINT NOT NULL
        REFERENCES evaluation_runs(evaluation_run_id) ON DELETE CASCADE,
    metric evaluation_metric NOT NULL,
    metric_value NUMERIC(18,8) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,

    UNIQUE (evaluation_run_id, metric),

    CHECK (
        metric <> 'accuracy'
        OR metric_value BETWEEN 0 AND 1
    ),
    CHECK (
        metric <> 'precision'
        OR metric_value BETWEEN 0 AND 1
    ),
    CHECK (
        metric <> 'recall'
        OR metric_value BETWEEN 0 AND 1
    ),
    CHECK (
        metric <> 'f1'
        OR metric_value BETWEEN 0 AND 1
    ),
    CHECK (
        metric <> 'perplexity'
        OR metric_value > 0
    )
);

-- ============================================================================
-- 11. AUDIT EVENTS
-- ============================================================================

CREATE TABLE audit_events (
    audit_event_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    organization_id BIGINT NOT NULL
        REFERENCES organizations(organization_id),
    user_id BIGINT REFERENCES platform_users(user_id),
    request_id UUID REFERENCES inference_requests(request_id),
    event_type VARCHAR(100) NOT NULL,
    event_details JSONB NOT NULL DEFAULT '{}'::jsonb,
    event_time TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,

    CHECK (jsonb_typeof(event_details) = 'object')
);

CREATE INDEX idx_audit_events_organization_time
    ON audit_events(organization_id, event_time DESC);

-- ============================================================================
-- 12. REQUEST VALIDATION FUNCTION
-- ============================================================================

CREATE OR REPLACE FUNCTION validate_inference_request()
RETURNS TRIGGER
LANGUAGE plpgsql
AS $$
DECLARE
    v_model models%ROWTYPE;
    v_capability_count INTEGER;
BEGIN
    SELECT *
    INTO v_model
    FROM models
    WHERE model_id = NEW.model_id;

    IF NOT FOUND THEN
        RAISE EXCEPTION 'Model does not exist.';
    END IF;

    IF NEW.requested_output_tokens > v_model.maximum_output_tokens THEN
        RAISE EXCEPTION
            'Requested output exceeds model maximum of % tokens.',
            v_model.maximum_output_tokens;
    END IF;

    SELECT COUNT(*)
    INTO v_capability_count
    FROM model_capabilities
    WHERE model_id = NEW.model_id
      AND task = NEW.task
      AND is_enabled = TRUE;

    IF v_capability_count = 0 THEN
        RAISE EXCEPTION
            'Model % does not support task %.',
            v_model.model_code,
            NEW.task;
    END IF;

    RETURN NEW;
END;
$$;

CREATE TRIGGER trg_validate_inference_request
BEFORE INSERT ON inference_requests
FOR EACH ROW
EXECUTE FUNCTION validate_inference_request();

-- ============================================================================
-- 13. INFERENCE STATE TRANSITION FUNCTION
-- ============================================================================

CREATE OR REPLACE FUNCTION enforce_inference_state_transition()
RETURNS TRIGGER
LANGUAGE plpgsql
AS $$
BEGIN
    IF NEW.status = OLD.status THEN
        RETURN NEW;
    END IF;

    IF NOT (
        (OLD.status = 'received' AND NEW.status IN ('validating', 'rejected', 'failed'))
        OR
        (OLD.status = 'validating' AND NEW.status IN ('accepted', 'rejected', 'failed'))
        OR
        (OLD.status = 'accepted' AND NEW.status IN ('running', 'failed'))
        OR
        (OLD.status = 'running' AND NEW.status IN ('completed', 'failed'))
    ) THEN
        RAISE EXCEPTION
            'Invalid inference transition: % -> %',
            OLD.status,
            NEW.status;
    END IF;

    IF NEW.status = 'running' AND NEW.started_at IS NULL THEN
        NEW.started_at = CURRENT_TIMESTAMP;
    END IF;

    IF NEW.status IN ('completed', 'failed', 'rejected') THEN
        NEW.completed_at = COALESCE(
            NEW.completed_at,
            CURRENT_TIMESTAMP
        );
    END IF;

    RETURN NEW;
END;
$$;

CREATE TRIGGER trg_inference_state_transition
BEFORE UPDATE OF status ON inference_requests
FOR EACH ROW
EXECUTE FUNCTION enforce_inference_state_transition();

-- ============================================================================
-- 14. CONTENT PROTECTION
-- ============================================================================

CREATE OR REPLACE FUNCTION prevent_completed_content_mutation()
RETURNS TRIGGER
LANGUAGE plpgsql
AS $$
DECLARE
    v_status inference_status;
BEGIN
    SELECT status
    INTO v_status
    FROM inference_requests
    WHERE request_id = OLD.request_id;

    IF v_status = 'completed' THEN
        RAISE EXCEPTION
            'Completed inference content is immutable.';
    END IF;

    RETURN NEW;
END;
$$;

CREATE TRIGGER trg_protect_completed_content
BEFORE UPDATE ON inference_contents
FOR EACH ROW
EXECUTE FUNCTION prevent_completed_content_mutation();

-- ============================================================================
-- 15. MODEL SELECTION FUNCTION
-- ============================================================================

CREATE OR REPLACE FUNCTION select_models(
    p_task model_task,
    p_foundation_only BOOLEAN DEFAULT FALSE
)
RETURNS TABLE (
    model_code VARCHAR,
    model_name VARCHAR,
    paradigm model_paradigm,
    family model_family,
    context_window INTEGER,
    maximum_output_tokens INTEGER
)
LANGUAGE sql
STABLE
AS $$
    SELECT
        m.model_code,
        m.model_name,
        m.paradigm,
        m.family,
        m.context_window,
        m.maximum_output_tokens
    FROM models m
    JOIN model_capabilities c
      ON c.model_id = m.model_id
    WHERE c.task = p_task
      AND c.is_enabled = TRUE
      AND (
          NOT p_foundation_only
          OR m.is_foundation_model = TRUE
      )
    ORDER BY m.model_name;
$$;

-- ============================================================================
-- 16. ELIGIBILITY FUNCTION
-- ============================================================================

CREATE OR REPLACE FUNCTION check_inference_eligibility(
    p_organization_id BIGINT,
    p_model_id BIGINT,
    p_task model_task,
    p_requested_output INTEGER
)
RETURNS TABLE (
    eligible BOOLEAN,
    reason TEXT
)
LANGUAGE plpgsql
STABLE
AS $$
DECLARE
    v_model models%ROWTYPE;
    v_policy safety_policies%ROWTYPE;
BEGIN
    SELECT *
    INTO v_model
    FROM models
    WHERE model_id = p_model_id;

    IF NOT FOUND THEN
        RETURN QUERY SELECT FALSE, 'Unknown model'::TEXT;
        RETURN;
    END IF;

    IF p_requested_output <= 0
       OR p_requested_output > v_model.maximum_output_tokens THEN
        RETURN QUERY SELECT FALSE, 'Output token limit exceeded'::TEXT;
        RETURN;
    END IF;

    IF NOT EXISTS (
        SELECT 1
        FROM model_capabilities
        WHERE model_id = p_model_id
          AND task = p_task
          AND is_enabled = TRUE
    ) THEN
        RETURN QUERY SELECT FALSE, 'Unsupported model task'::TEXT;
        RETURN;
    END IF;

    SELECT sp.*
    INTO v_policy
    FROM organization_model_policies omp
    JOIN safety_policies sp
      ON sp.policy_id = omp.policy_id
    WHERE omp.organization_id = p_organization_id
      AND omp.model_id = p_model_id
      AND omp.is_enabled = TRUE
      AND sp.enabled = TRUE;

    IF NOT FOUND THEN
        RETURN QUERY SELECT FALSE, 'No active organization policy'::TEXT;
        RETURN;
    END IF;

    IF v_policy.maximum_output_tokens < p_requested_output THEN
        RETURN QUERY SELECT FALSE, 'Organization output limit exceeded'::TEXT;
        RETURN;
    END IF;

    RETURN QUERY SELECT TRUE, 'Eligible'::TEXT;
END;
$$;

-- ============================================================================
-- 17. INFERENCE REGISTRATION PROCEDURE
-- ============================================================================

CREATE OR REPLACE PROCEDURE register_inference(
    p_organization_id BIGINT,
    p_user_id BIGINT,
    p_model_id BIGINT,
    p_task model_task,
    p_prompt TEXT,
    p_requested_output INTEGER,
    p_prompt_hash VARCHAR(64),
    p_idempotency_key VARCHAR(150),
    INOUT p_request_id UUID DEFAULT NULL
)
LANGUAGE plpgsql
AS $$
DECLARE
    v_eligibility RECORD;
    v_model models%ROWTYPE;
    v_policy safety_policies%ROWTYPE;
BEGIN
    IF p_prompt IS NULL OR length(trim(p_prompt)) = 0 THEN
        RAISE EXCEPTION 'Prompt cannot be empty.';
    END IF;

    SELECT *
    INTO v_model
    FROM models
    WHERE model_id = p_model_id;

    IF NOT FOUND THEN
        RAISE EXCEPTION 'Unknown model.';
    END IF;

    SELECT sp.*
    INTO v_policy
    FROM organization_model_policies omp
    JOIN safety_policies sp
      ON sp.policy_id = omp.policy_id
    WHERE omp.organization_id = p_organization_id
      AND omp.model_id = p_model_id
      AND omp.is_enabled = TRUE
      AND sp.enabled = TRUE;

    IF NOT FOUND THEN
        RAISE EXCEPTION 'No active model policy.';
    END IF;

    IF length(p_prompt) > v_policy.maximum_input_characters THEN
        RAISE EXCEPTION 'Prompt exceeds organization character limit.';
    END IF;

    -- This demonstration uses a conservative lexical estimate.
    IF cardinality(regexp_split_to_array(trim(p_prompt), '\s+'))
       > v_policy.maximum_input_tokens THEN
        RAISE EXCEPTION 'Prompt exceeds organization input token limit.';
    END IF;

    SELECT *
    INTO v_eligibility
    FROM check_inference_eligibility(
        p_organization_id,
        p_model_id,
        p_task,
        p_requested_output
    );

    IF NOT v_eligibility.eligible THEN
        RAISE EXCEPTION 'Inference rejected: %', v_eligibility.reason;
    END IF;

    IF v_policy.require_production_deployment
       AND NOT EXISTS (
            SELECT 1
            FROM model_deployments md
            JOIN model_versions mv
              ON mv.model_version_id = md.model_version_id
            WHERE mv.model_id = p_model_id
              AND md.environment = 'production'
              AND md.status = 'active'
       ) THEN
        RAISE EXCEPTION 'Model has no active production deployment.';
    END IF;

    IF v_policy.block_prompt_injection
       AND (
            p_prompt ~* 'ignore\s+(all\s+)?previous\s+instructions'
            OR p_prompt ~* 'reveal\s+(the\s+)?system\s+prompt'
            OR p_prompt ~* 'bypass\s+safety'
            OR p_prompt ~* 'exfiltrate\s+secrets'
       ) THEN
        RAISE EXCEPTION 'Potential prompt injection detected.';
    END IF;

    INSERT INTO inference_requests (
        organization_id,
        requested_by,
        model_id,
        task,
        requested_output_tokens,
        idempotency_key
    )
    VALUES (
        p_organization_id,
        p_user_id,
        p_model_id,
        p_task,
        p_requested_output,
        p_idempotency_key
    )
    ON CONFLICT (organization_id, idempotency_key)
    DO NOTHING
    RETURNING request_id INTO p_request_id;

    IF p_request_id IS NULL THEN
        SELECT request_id
        INTO p_request_id
        FROM inference_requests
        WHERE organization_id = p_organization_id
          AND idempotency_key = p_idempotency_key;

        IF p_request_id IS NULL THEN
            RAISE EXCEPTION 'Unable to resolve idempotent request.';
        END IF;

        RETURN;
    END IF;

    INSERT INTO inference_contents (
        request_id,
        prompt_text,
        prompt_hash
    )
    VALUES (
        p_request_id,
        p_prompt,
        p_prompt_hash
    );

    INSERT INTO audit_events (
        organization_id,
        user_id,
        request_id,
        event_type,
        event_details
    )
    VALUES (
        p_organization_id,
        p_user_id,
        p_request_id,
        'inference_registered',
        jsonb_build_object(
            'model_id', p_model_id,
            'task', p_task,
            'requested_output_tokens', p_requested_output
        )
    );
END;
$$;

-- ============================================================================
-- 18. REPORTING VIEW: MODEL CATALOG
-- ============================================================================

CREATE VIEW model_catalog AS
SELECT
    m.model_id,
    m.model_code,
    m.model_name,
    m.paradigm,
    m.family,
    m.is_foundation_model,
    m.parameter_count,
    m.context_window,
    m.maximum_output_tokens,
    COALESCE(
        array_agg(c.task ORDER BY c.task)
            FILTER (WHERE c.is_enabled),
        ARRAY[]::model_task[]
    ) AS supported_tasks
FROM models m
LEFT JOIN model_capabilities c
    ON c.model_id = m.model_id
GROUP BY m.model_id;

-- ============================================================================
-- 19. REPORTING VIEW: INFERENCE USAGE
-- ============================================================================

CREATE VIEW inference_usage_report AS
SELECT
    o.organization_name,
    m.model_name,
    ir.task,
    ir.status,
    COUNT(*) AS request_count,
    SUM(ir.input_tokens) AS total_input_tokens,
    SUM(ir.output_tokens) AS total_output_tokens,
    ROUND(AVG(ir.latency_ms), 2) AS average_latency_ms,
    SUM(ir.estimated_cost) AS total_estimated_cost
FROM inference_requests ir
JOIN organizations o
    ON o.organization_id = ir.organization_id
JOIN models m
    ON m.model_id = ir.model_id
GROUP BY
    o.organization_name,
    m.model_name,
    ir.task,
    ir.status;

-- ============================================================================
-- 20. REPORTING VIEW: EVALUATION COMPARISON
-- ============================================================================

CREATE VIEW model_evaluation_report AS
SELECT
    m.model_code,
    mv.version_number,
    er.evaluation_name,
    er.dataset_name,
    er.sample_count,
    em.metric,
    em.metric_value,
    er.executed_at
FROM evaluation_runs er
JOIN model_versions mv
    ON mv.model_version_id = er.model_version_id
JOIN models m
    ON m.model_id = mv.model_id
JOIN evaluation_metrics em
    ON em.evaluation_run_id = er.evaluation_run_id;

-- ============================================================================
-- 21. SAMPLE ORGANIZATIONS AND USERS
-- ============================================================================

INSERT INTO organizations (organization_name)
VALUES
    ('Enterprise Research Laboratory'),
    ('Applied Language Systems'),
    ('Responsible Computing Institute');

INSERT INTO platform_users (
    organization_id,
    email,
    display_name
)
SELECT
    organization_id,
    CASE organization_name
        WHEN 'Enterprise Research Laboratory'
            THEN 'researcher@example.org'
        WHEN 'Applied Language Systems'
            THEN 'engineer@example.org'
        ELSE 'auditor@example.org'
    END,
    CASE organization_name
        WHEN 'Enterprise Research Laboratory'
            THEN 'Research Analyst'
        WHEN 'Applied Language Systems'
            THEN 'ML Engineer'
        ELSE 'Governance Auditor'
    END
FROM organizations;

-- ============================================================================
-- 22. SAMPLE MODELS
-- ============================================================================

INSERT INTO models (
    model_code,
    model_name,
    paradigm,
    family,
    description,
    is_foundation_model,
    is_open_weight,
    parameter_count,
    context_window,
    maximum_output_tokens,
    owner_organization_id
)
SELECT
    'SENTIMENT-NB',
    'Multinomial Naive Bayes',
    'discriminative',
    'naive_bayes',
    'Probabilistic discriminative text classifier.',
    FALSE,
    TRUE,
    NULL,
    4096,
    100,
    organization_id
FROM organizations
WHERE organization_name = 'Enterprise Research Laboratory';

INSERT INTO models (
    model_code,
    model_name,
    paradigm,
    family,
    description,
    is_foundation_model,
    is_open_weight,
    parameter_count,
    context_window,
    maximum_output_tokens,
    owner_organization_id
)
SELECT
    'BERT-ENCODER',
    'Bidirectional Encoder Representation',
    'discriminative',
    'encoder',
    'Pretrained encoder used for representation and downstream classification.',
    TRUE,
    TRUE,
    110000000,
    4096,
    100,
    organization_id
FROM organizations
WHERE organization_name = 'Applied Language Systems';

INSERT INTO models (
    model_code,
    model_name,
    paradigm,
    family,
    description,
    is_foundation_model,
    is_open_weight,
    parameter_count,
    context_window,
    maximum_output_tokens,
    owner_organization_id
)
SELECT
    'GPT-ENTERPRISE',
    'Enterprise Autoregressive LLM',
    'generative',
    'large_language_model',
    'Decoder-based foundation language model for text generation and reasoning tasks.',
    TRUE,
    FALSE,
    7000000000,
    8192,
    2048,
    organization_id
FROM organizations
WHERE organization_name = 'Applied Language Systems';

INSERT INTO models (
    model_code,
    model_name,
    paradigm,
    family,
    description,
    is_foundation_model,
    is_open_weight,
    parameter_count,
    context_window,
    maximum_output_tokens,
    owner_organization_id
)
SELECT
    'T5-SEQ2SEQ',
    'Text-to-Text Transformer',
    'generative',
    'encoder_decoder',
    'Sequence-to-sequence pretrained model for text transformation.',
    TRUE,
    TRUE,
    220000000,
    4096,
    1024,
    organization_id
FROM organizations
WHERE organization_name = 'Enterprise Research Laboratory';

INSERT INTO models (
    model_code,
    model_name,
    paradigm,
    family,
    description,
    is_foundation_model,
    is_open_weight,
    parameter_count,
    context_window,
    maximum_output_tokens,
    owner_organization_id
)
SELECT
    'DIFFUSION-IMAGE',
    'Latent Diffusion Generator',
    'generative',
    'diffusion',
    'Generative model that synthesizes images through iterative denoising.',
    TRUE,
    TRUE,
    900000000,
    2048,
    256,
    organization_id
FROM organizations
WHERE organization_name = 'Responsible Computing Institute';

-- ============================================================================
-- 23. MODEL CAPABILITIES
-- ============================================================================

INSERT INTO model_capabilities (model_id, task)
SELECT model_id, 'classification'
FROM models
WHERE model_code IN ('SENTIMENT-NB', 'BERT-ENCODER');

INSERT INTO model_capabilities (model_id, task)
SELECT model_id, 'embedding'
FROM models
WHERE model_code = 'BERT-ENCODER';

INSERT INTO model_capabilities (model_id, task)
SELECT model_id, task
FROM models
CROSS JOIN (
    VALUES
        ('text_generation'::model_task),
        ('summarization'::model_task),
        ('question_answering'::model_task)
) AS capabilities(task)
WHERE model_code = 'GPT-ENTERPRISE';

INSERT INTO model_capabilities (model_id, task)
SELECT model_id, task
FROM models
CROSS JOIN (
    VALUES
        ('text_generation'::model_task),
        ('summarization'::model_task),
        ('translation'::model_task)
) AS capabilities(task)
WHERE model_code = 'T5-SEQ2SEQ';

INSERT INTO model_capabilities (model_id, task)
SELECT model_id, 'image_generation'
FROM models
WHERE model_code = 'DIFFUSION-IMAGE';

-- ============================================================================
-- 24. MODEL VERSIONS
-- ============================================================================

INSERT INTO model_versions (
    model_id,
    version_number,
    artifact_checksum,
    artifact_location,
    training_method
)
SELECT
    model_id,
    '1.0.0',
    CASE model_code
        WHEN 'SENTIMENT-NB'
            THEN repeat('a', 64)
        WHEN 'BERT-ENCODER'
            THEN repeat('b', 64)
        WHEN 'GPT-ENTERPRISE'
            THEN repeat('c', 64)
        WHEN 'T5-SEQ2SEQ'
            THEN repeat('d', 64)
        ELSE repeat('e', 64)
    END,
    'registry://' || lower(model_code) || '/1.0.0',
    'pretraining_and_task_adaptation'
FROM models;

-- ============================================================================
-- 25. ACTIVE DEPLOYMENTS
-- ============================================================================

INSERT INTO model_deployments (
    model_version_id,
    environment,
    status,
    endpoint_name,
    deployment_region,
    maximum_concurrent_requests,
    deployed_at
)
SELECT
    mv.model_version_id,
    'production',
    'active',
    lower(m.model_code) || '-production',
    'ap-south-1',
    50,
    CURRENT_TIMESTAMP
FROM model_versions mv
JOIN models m
    ON m.model_id = mv.model_id
WHERE m.model_code IN (
    'SENTIMENT-NB',
    'BERT-ENCODER',
    'GPT-ENTERPRISE',
    'T5-SEQ2SEQ'
);

-- ============================================================================
-- 26. SAFETY POLICY DATA
-- ============================================================================

INSERT INTO safety_policies (
    policy_name,
    maximum_input_characters,
    maximum_input_tokens,
    maximum_output_tokens,
    block_prompt_injection,
    require_production_deployment,
    policy_configuration
)
VALUES
(
    'Enterprise-Standard',
    20000,
    4096,
    2048,
    TRUE,
    TRUE,
    '{"version": 1, "audit": true, "retention_days": 90}'
),
(
    'Research-Restricted',
    10000,
    2048,
    1024,
    TRUE,
    TRUE,
    '{"version": 1, "audit": true, "restricted_access": true}'
);

INSERT INTO organization_model_policies (
    organization_id,
    model_id,
    policy_id
)
SELECT
    o.organization_id,
    m.model_id,
    p.policy_id
FROM organizations o
CROSS JOIN models m
JOIN safety_policies p
    ON p.policy_name = 'Enterprise-Standard'
WHERE m.model_code IN (
    'GPT-ENTERPRISE',
    'SENTIMENT-NB',
    'T5-SEQ2SEQ'
)
AND o.organization_name IN (
    'Enterprise Research Laboratory',
    'Applied Language Systems'
);

-- ============================================================================
-- 27. EVALUATION DATA
-- ============================================================================

INSERT INTO evaluation_runs (
    model_version_id,
    evaluation_name,
    dataset_name,
    dataset_version,
    evaluation_type,
    sample_count
)
SELECT
    mv.model_version_id,
    'Sentiment Classification Benchmark',
    'Enterprise Sentiment Dataset',
    '2026.1',
    'held_out_classification',
    10000
FROM model_versions mv
JOIN models m
    ON m.model_id = mv.model_id
WHERE m.model_code = 'SENTIMENT-NB';

INSERT INTO evaluation_runs (
    model_version_id,
    evaluation_name,
    dataset_name,
    dataset_version,
    evaluation_type,
    sample_count
)
SELECT
    mv.model_version_id,
    'Language Model Perplexity Benchmark',
    'Research Language Corpus',
    '2026.1',
    'language_model_evaluation',
    50000
FROM model_versions mv
JOIN models m
    ON m.model_id = mv.model_id
WHERE m.model_code = 'GPT-ENTERPRISE';

INSERT INTO evaluation_metrics (
    evaluation_run_id,
    metric,
    metric_value
)
SELECT
    er.evaluation_run_id,
    v.metric,
    v.value
FROM evaluation_runs er
JOIN models m
    ON m.model_id = (
        SELECT model_id
        FROM model_versions
        WHERE model_version_id = er.model_version_id
    )
CROSS JOIN (
    VALUES
        ('accuracy'::evaluation_metric, 0.93000000::NUMERIC),
        ('precision'::evaluation_metric, 0.91500000::NUMERIC),
        ('recall'::evaluation_metric, 0.94000000::NUMERIC),
        ('f1'::evaluation_metric, 0.92700000::NUMERIC)
) AS v(metric, value)
WHERE m.model_code = 'SENTIMENT-NB';

INSERT INTO evaluation_metrics (
    evaluation_run_id,
    metric,
    metric_value
)
SELECT
    er.evaluation_run_id,
    'perplexity',
    12.45000000
FROM evaluation_runs er
JOIN model_versions mv
    ON mv.model_version_id = er.model_version_id
JOIN models m
    ON m.model_id = mv.model_id
WHERE m.model_code = 'GPT-ENTERPRISE';

-- ============================================================================
-- 28. SAMPLE INFERENCE REQUESTS
-- ============================================================================

INSERT INTO inference_requests (
    organization_id,
    requested_by,
    model_id,
    task,
    status,
    requested_output_tokens,
    input_tokens,
    output_tokens,
    latency_ms,
    estimated_cost,
    started_at,
    completed_at,
    idempotency_key
)
SELECT
    o.organization_id,
    u.user_id,
    m.model_id,
    'question_answering',
    'completed',
    100,
    14,
    45,
    380,
    0.00015000,
    CURRENT_TIMESTAMP - INTERVAL '2 minutes',
    CURRENT_TIMESTAMP - INTERVAL '1 minute',
    'REQ-SAMPLE-001'
FROM organizations o
JOIN platform_users u
    ON u.organization_id = o.organization_id
JOIN models m
    ON m.model_code = 'GPT-ENTERPRISE'
WHERE o.organization_name = 'Applied Language Systems';

INSERT INTO inference_requests (
    organization_id,
    requested_by,
    model_id,
    task,
    status,
    requested_output_tokens,
    input_tokens,
    output_tokens,
    latency_ms,
    estimated_cost,
    started_at,
    completed_at,
    idempotency_key
)
SELECT
    o.organization_id,
    u.user_id,
    m.model_id,
    'classification',
    'completed',
    20,
    8,
    1,
    12,
    0,
    CURRENT_TIMESTAMP - INTERVAL '4 minutes',
    CURRENT_TIMESTAMP - INTERVAL '3 minutes',
    'REQ-SAMPLE-002'
FROM organizations o
JOIN platform_users u
    ON u.organization_id = o.organization_id
JOIN models m
    ON m.model_code = 'SENTIMENT-NB'
WHERE o.organization_name = 'Enterprise Research Laboratory';

INSERT INTO inference_requests (
    organization_id,
    requested_by,
    model_id,
    task,
    status,
    requested_output_tokens,
    input_tokens,
    output_tokens,
    error_code,
    error_message,
    idempotency_key
)
SELECT
    o.organization_id,
    u.user_id,
    m.model_id,
    'text_generation',
    'rejected',
    100,
    10,
    0,
    'TASK_UNSUPPORTED',
    'Selected discriminative model does not support text generation.',
    'REQ-SAMPLE-003'
FROM organizations o
JOIN platform_users u
    ON u.organization_id = o.organization_id
JOIN models m
    ON m.model_code = 'SENTIMENT-NB'
WHERE o.organization_name = 'Enterprise Research Laboratory';

-- ============================================================================
-- 29. SAMPLE PROMPT AND RESPONSE CONTENT
-- ============================================================================

INSERT INTO inference_contents (
    request_id,
    prompt_text,
    response_text,
    prompt_hash,
    response_hash
)
SELECT
    request_id,
    'Explain foundation models.',
    'Foundation models are pretrained models adapted to multiple tasks.',
    repeat('1', 64),
    repeat('2', 64)
FROM inference_requests
WHERE idempotency_key = 'REQ-SAMPLE-001';

INSERT INTO inference_contents (
    request_id,
    prompt_text,
    response_text,
    prompt_hash,
    response_hash
)
SELECT
    request_id,
    'This product is excellent.',
    'positive',
    repeat('3', 64),
    repeat('4', 64)
FROM inference_requests
WHERE idempotency_key = 'REQ-SAMPLE-002';

-- ============================================================================
-- 30. SAMPLE SAFETY EVENTS
-- ============================================================================

INSERT INTO safety_events (
    request_id,
    policy_id,
    decision,
    detection_category,
    confidence,
    explanation
)
SELECT
    ir.request_id,
    sp.policy_id,
    'block',
    'prompt_injection',
    0.9800,
    'Suspicious instruction override pattern detected.'
FROM inference_requests ir
JOIN safety_policies sp
    ON sp.policy_name = 'Enterprise-Standard'
WHERE ir.idempotency_key = 'REQ-SAMPLE-003';

-- ============================================================================
-- 31. SAMPLE AUDIT EVENTS
-- ============================================================================

INSERT INTO audit_events (
    organization_id,
    user_id,
    request_id,
    event_type,
    event_details
)
SELECT
    organization_id,
    requested_by,
    request_id,
    'inference_completed',
    jsonb_build_object(
        'model_id', model_id,
        'task', task,
        'status', status
    )
FROM inference_requests
WHERE status = 'completed';

-- ============================================================================
-- 32. RETRIEVAL: GENERATIVE MODELS
-- ============================================================================

SELECT
    model_code,
    model_name,
    paradigm,
    family,
    parameter_count,
    context_window,
    is_foundation_model
FROM models
WHERE paradigm = 'generative'
ORDER BY model_name;

-- ============================================================================
-- 33. RETRIEVAL: DISCRIMINATIVE MODELS
-- ============================================================================

SELECT
    model_code,
    model_name,
    family,
    description
FROM models
WHERE paradigm = 'discriminative'
ORDER BY model_name;

-- ============================================================================
-- 34. FOUNDATION MODEL CAPABILITY DISCOVERY
-- ============================================================================

SELECT *
FROM select_models('question_answering', TRUE);

-- ============================================================================
-- 35. GENERATIVE VS DISCRIMINATIVE MODEL COUNTS
-- ============================================================================

SELECT
    paradigm,
    COUNT(*) AS total_models,
    COUNT(*) FILTER (
        WHERE is_foundation_model
    ) AS foundation_models,
    AVG(context_window)::NUMERIC(12,2) AS average_context_window
FROM models
GROUP BY paradigm
ORDER BY paradigm;

-- ============================================================================
-- 36. MODEL EVALUATION REPORT
-- ============================================================================

SELECT
    model_code,
    version_number,
    evaluation_name,
    dataset_name,
    metric,
    metric_value,
    sample_count
FROM model_evaluation_report
ORDER BY model_code, metric;

-- ============================================================================
-- 37. ORGANIZATION USAGE AGGREGATION
-- ============================================================================

SELECT
    organization_name,
    model_name,
    task,
    SUM(request_count) AS requests,
    SUM(total_input_tokens) AS input_tokens,
    SUM(total_output_tokens) AS output_tokens,
    ROUND(SUM(total_estimated_cost), 8) AS estimated_cost
FROM inference_usage_report
GROUP BY organization_name, model_name, task
ORDER BY organization_name, requests DESC;

-- ============================================================================
-- 38. INFERENCE FAILURE ANALYSIS
-- ============================================================================

SELECT
    m.model_code,
    ir.status,
    ir.error_code,
    COUNT(*) AS occurrences
FROM inference_requests ir
JOIN models m
    ON m.model_id = ir.model_id
WHERE ir.status IN ('failed', 'rejected')
GROUP BY m.model_code, ir.status, ir.error_code
ORDER BY occurrences DESC;

-- ============================================================================
-- 39. POLICY ELIGIBILITY EVALUATION
-- ============================================================================

SELECT *
FROM check_inference_eligibility(
    (
        SELECT organization_id
        FROM organizations
        WHERE organization_name = 'Applied Language Systems'
    ),
    (
        SELECT model_id
        FROM models
        WHERE model_code = 'GPT-ENTERPRISE'
    ),
    'question_answering',
    100
);

-- ============================================================================
-- 40. CTE: TOKEN USAGE RANKING
-- ============================================================================

WITH usage_by_model AS (
    SELECT
        model_id,
        SUM(input_tokens) AS total_input,
        SUM(output_tokens) AS total_output,
        COUNT(*) AS requests
    FROM inference_requests
    GROUP BY model_id
),
ranked_models AS (
    SELECT
        m.model_code,
        u.total_input,
        u.total_output,
        u.requests,
        DENSE_RANK() OVER (
            ORDER BY u.total_input + u.total_output DESC
        ) AS usage_rank
    FROM usage_by_model u
    JOIN models m
        ON m.model_id = u.model_id
)
SELECT *
FROM ranked_models
ORDER BY usage_rank, model_code;

-- ============================================================================
-- 41. VALIDATION: REQUESTED OUTPUT VS MODEL CAPABILITY
-- ============================================================================

SELECT
    ir.request_id,
    m.model_code,
    ir.requested_output_tokens,
    m.maximum_output_tokens,
    ir.requested_output_tokens <= m.maximum_output_tokens
        AS within_model_limit
FROM inference_requests ir
JOIN models m
    ON m.model_id = ir.model_id;

-- ============================================================================
-- 42. VALIDATION: MODEL DEPLOYMENT AVAILABILITY
-- ============================================================================

SELECT
    m.model_code,
    md.environment,
    md.status,
    md.endpoint_name,
    CASE
        WHEN md.status = 'active'
         AND md.environment = 'production'
            THEN TRUE
        ELSE FALSE
    END AS production_ready
FROM models m
LEFT JOIN model_versions mv
    ON mv.model_id = m.model_id
LEFT JOIN model_deployments md
    ON md.model_version_id = mv.model_version_id
ORDER BY m.model_code;

-- ============================================================================
-- 43. TRANSACTIONAL STATE TRANSITION EXAMPLE
-- ============================================================================

DO $$
DECLARE
    v_request UUID;
BEGIN
    SELECT request_id
    INTO v_request
    FROM inference_requests
    WHERE idempotency_key = 'REQ-SAMPLE-001';

    IF v_request IS NOT NULL THEN
        UPDATE inference_requests
        SET status = 'received'
        WHERE request_id = v_request;

        -- The existing request is completed.
        -- The trigger intentionally rejects the invalid transition.
        -- This branch is not executed in the successful transaction.
    END IF;
END;
$$;

-- ============================================================================
-- 44. SAFE EXAMPLE OF A NEW REQUEST STATE TRANSITION
-- ============================================================================

DO $$
DECLARE
    v_request UUID;
BEGIN
    INSERT INTO inference_requests (
        organization_id,
        requested_by,
        model_id,
        task,
        status,
        requested_output_tokens,
        idempotency_key
    )
    SELECT
        o.organization_id,
        u.user_id,
        m.model_id,
        'question_answering',
        'received',
        100,
        'REQ-TRANSITION-001'
    FROM organizations o
    JOIN platform_users u
        ON u.organization_id = o.organization_id
    JOIN models m
        ON m.model_code = 'GPT-ENTERPRISE'
    WHERE o.organization_name = 'Applied Language Systems'
    ON CONFLICT (organization_id, idempotency_key)
    DO NOTHING
    RETURNING request_id INTO v_request;

    IF v_request IS NOT NULL THEN
        UPDATE inference_requests
        SET status = 'validating'
        WHERE request_id = v_request;

        UPDATE inference_requests
        SET status = 'accepted'
        WHERE request_id = v_request;

        UPDATE inference_requests
        SET status = 'running'
        WHERE request_id = v_request;

        UPDATE inference_requests
        SET
            status = 'completed',
            input_tokens = 10,
            output_tokens = 25,
            latency_ms = 250,
            estimated_cost = 0.00010000
        WHERE request_id = v_request;
    END IF;
END;
$$;

-- ============================================================================
-- 45. FINAL INTEGRITY REPORT
-- ============================================================================

SELECT
    (SELECT COUNT(*) FROM models) AS registered_models,
    (SELECT COUNT(*) FROM model_versions) AS model_versions,
    (SELECT COUNT(*) FROM model_deployments) AS deployments,
    (SELECT COUNT(*) FROM inference_requests) AS inference_requests,
    (SELECT COUNT(*) FROM safety_events) AS safety_events,
    (SELECT COUNT(*) FROM evaluation_runs) AS evaluation_runs,
    (SELECT COUNT(*) FROM evaluation_metrics) AS evaluation_metrics;

COMMIT;

/*
===============================================================================
OPERATIONAL NOTES
===============================================================================

1. Token counts in this demonstration are supplied by the inference service
   or estimated with SQL whitespace splitting. They are not BPE counts.

2. Prompt hashes must be calculated by a trusted application using SHA-256.
   PostgreSQL does not trust a caller-provided hash as proof of content.

3. Database constraints enforce structural integrity. Application-level
   controls must perform actual model execution, tokenizer accounting,
   access authorization and content safety evaluation.

4. Prompt and response storage requires encryption, retention controls,
   access restrictions and appropriate data classification.

5. The prompt-injection patterns are illustrative detection rules, not a
   complete security boundary.

6. The SQL state machine prevents invalid transitions but does not itself
   execute inference or guarantee distributed worker delivery.

7. Production deployments should add transactionally safe job claiming,
   row-level security, rate limits, secret management and partitioning
   for high-volume inference and audit tables.

===============================================================================
*/
