-- ============================================================
-- ADVANCED COMPUTER VISION
-- YOLO, FASTER R-CNN, SEMANTIC AND INSTANCE SEGMENTATION
-- PostgreSQL 15+
--
-- Models:
--   Organizations and users
--   Computer vision projects
--   Datasets and image assets
--   Dataset annotations
--   Model versions and configurations
--   Model inference runs
--   Detection results
--   Faster R-CNN region proposals
--   Semantic segmentation results
--   Instance segmentation results
--   Evaluation metrics
--   Model governance and audit history
--   Inference eligibility and reporting
--
-- Execute as a database role authorized to create schemas.
-- ============================================================

BEGIN;

CREATE SCHEMA IF NOT EXISTS computer_vision;

SET search_path TO computer_vision, public;

-- ============================================================
-- 1. ENUMERATIONS
-- ============================================================

CREATE TYPE model_family AS ENUM (
    'YOLO',
    'FASTER_RCNN',
    'MASK_RCNN',
    'SEGMENTATION_ONLY'
);

CREATE TYPE task_type AS ENUM (
    'OBJECT_DETECTION',
    'SEMANTIC_SEGMENTATION',
    'INSTANCE_SEGMENTATION',
    'MULTITASK'
);

CREATE TYPE run_status AS ENUM (
    'QUEUED',
    'RUNNING',
    'COMPLETED',
    'FAILED',
    'CANCELLED'
);

CREATE TYPE annotation_type AS ENUM (
    'BOUNDING_BOX',
    'SEMANTIC_MASK',
    'INSTANCE_MASK'
);

CREATE TYPE approval_status AS ENUM (
    'PENDING',
    'APPROVED',
    'REJECTED'
);

-- ============================================================
-- 2. ORGANIZATIONS AND USERS
-- ============================================================

CREATE TABLE organizations (
    organization_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    organization_name VARCHAR(160) NOT NULL UNIQUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE users (
    user_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    organization_id BIGINT NOT NULL
        REFERENCES organizations(organization_id),
    username VARCHAR(100) NOT NULL,
    email VARCHAR(254) NOT NULL,
    role VARCHAR(30) NOT NULL CHECK (
        role IN (
            'ADMIN',
            'RESEARCHER',
            'ANNOTATOR',
            'EVALUATOR',
            'AUDITOR'
        )
    ),
    active BOOLEAN NOT NULL DEFAULT TRUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (organization_id, username),
    UNIQUE (organization_id, email),
    UNIQUE (organization_id, user_id)
);

-- ============================================================
-- 3. COMPUTER VISION PROJECTS
-- ============================================================

CREATE TABLE projects (
    project_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    organization_id BIGINT NOT NULL
        REFERENCES organizations(organization_id),
    project_name VARCHAR(160) NOT NULL,
    description TEXT,
    task task_type NOT NULL,
    created_by BIGINT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,

    FOREIGN KEY (organization_id, created_by)
        REFERENCES users(organization_id, user_id),

    UNIQUE (organization_id, project_name),
    UNIQUE (project_id, organization_id)
);

-- ============================================================
-- 4. DATASETS
-- ============================================================

CREATE TABLE datasets (
    dataset_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    project_id BIGINT NOT NULL
        REFERENCES projects(project_id),
    dataset_name VARCHAR(160) NOT NULL,
    version VARCHAR(40) NOT NULL,
    split_name VARCHAR(20) NOT NULL CHECK (
        split_name IN (
            'TRAIN',
            'VALIDATION',
            'TEST',
            'PRODUCTION'
        )
    ),
    license_name VARCHAR(120) NOT NULL,
    image_count BIGINT NOT NULL DEFAULT 0 CHECK (image_count >= 0),
    immutable BOOLEAN NOT NULL DEFAULT FALSE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,

    UNIQUE (project_id, dataset_name, version, split_name),
    UNIQUE (dataset_id, project_id)
);

CREATE TABLE image_assets (
    image_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    dataset_id BIGINT NOT NULL
        REFERENCES datasets(dataset_id),
    storage_key VARCHAR(500) NOT NULL UNIQUE,
    content_sha256 VARCHAR(64) NOT NULL CHECK (
        content_sha256 ~ '^[a-f0-9]{64}$'
    ),
    width INTEGER NOT NULL CHECK (width > 0),
    height INTEGER NOT NULL CHECK (height > 0),
    channels SMALLINT NOT NULL CHECK (channels IN (1, 3, 4)),
    file_size_bytes BIGINT NOT NULL CHECK (file_size_bytes > 0),
    mime_type VARCHAR(80) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,

    UNIQUE (dataset_id, content_sha256),
    UNIQUE (image_id, dataset_id)
);

CREATE INDEX idx_image_assets_dataset
ON image_assets(dataset_id);

CREATE INDEX idx_image_assets_dimensions
ON image_assets(width, height);

-- ============================================================
-- 5. CLASS TAXONOMY
-- ============================================================

CREATE TABLE object_classes (
    class_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    project_id BIGINT NOT NULL
        REFERENCES projects(project_id),
    class_name VARCHAR(100) NOT NULL,
    class_index INTEGER NOT NULL CHECK (class_index >= 0),
    color_hex VARCHAR(7) CHECK (
        color_hex IS NULL OR color_hex ~ '^#[0-9A-Fa-f]{6}$'
    ),
    UNIQUE (project_id, class_name),
    UNIQUE (project_id, class_index),
    UNIQUE (class_id, project_id)
);

-- ============================================================
-- 6. ANNOTATIONS
-- ============================================================

CREATE TABLE annotations (
    annotation_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    image_id BIGINT NOT NULL
        REFERENCES image_assets(image_id),
    class_id BIGINT NOT NULL
        REFERENCES object_classes(class_id),
    annotation_kind annotation_type NOT NULL,
    x1 DOUBLE PRECISION,
    y1 DOUBLE PRECISION,
    x2 DOUBLE PRECISION,
    y2 DOUBLE PRECISION,
    mask_storage_key VARCHAR(500),
    instance_number INTEGER,
    annotated_by BIGINT NOT NULL REFERENCES users(user_id),
    reviewed BOOLEAN NOT NULL DEFAULT FALSE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,

    CHECK (
        (
            annotation_kind = 'BOUNDING_BOX'
            AND x1 IS NOT NULL
            AND y1 IS NOT NULL
            AND x2 IS NOT NULL
            AND y2 IS NOT NULL
            AND x2 > x1
            AND y2 > y1
            AND mask_storage_key IS NULL
        )
        OR
        (
            annotation_kind IN ('SEMANTIC_MASK', 'INSTANCE_MASK')
            AND mask_storage_key IS NOT NULL
            AND x1 IS NULL
            AND y1 IS NULL
            AND x2 IS NULL
            AND y2 IS NULL
        )
    ),

    CHECK (
        instance_number IS NULL OR instance_number >= 0
    ),

    CHECK (
        annotation_kind <> 'INSTANCE_MASK'
        OR instance_number IS NOT NULL
    )
);

CREATE INDEX idx_annotations_image
ON annotations(image_id);

CREATE INDEX idx_annotations_class
ON annotations(class_id);

CREATE INDEX idx_annotations_reviewed
ON annotations(reviewed, created_at);

-- ============================================================
-- 7. MODEL REGISTRY
-- ============================================================

CREATE TABLE model_versions (
    model_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    project_id BIGINT NOT NULL
        REFERENCES projects(project_id),
    model_name VARCHAR(150) NOT NULL,
    version VARCHAR(50) NOT NULL,
    family model_family NOT NULL,
    task task_type NOT NULL,
    input_width INTEGER NOT NULL CHECK (input_width > 0),
    input_height INTEGER NOT NULL CHECK (input_height > 0),
    confidence_threshold DOUBLE PRECISION NOT NULL DEFAULT 0.25
        CHECK (
            confidence_threshold >= 0
            AND confidence_threshold <= 1
        ),
    nms_threshold DOUBLE PRECISION NOT NULL DEFAULT 0.45
        CHECK (
            nms_threshold >= 0
            AND nms_threshold <= 1
        ),
    maximum_detections INTEGER NOT NULL DEFAULT 100
        CHECK (maximum_detections > 0),
    weights_sha256 VARCHAR(64) NOT NULL CHECK (
        weights_sha256 ~ '^[a-f0-9]{64}$'
    ),
    approved BOOLEAN NOT NULL DEFAULT FALSE,
    approval_state approval_status NOT NULL DEFAULT 'PENDING',
    created_by BIGINT NOT NULL REFERENCES users(user_id),
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,

    UNIQUE (project_id, model_name, version),
    UNIQUE (model_id, project_id)
);

CREATE INDEX idx_model_versions_family
ON model_versions(family, task);

CREATE INDEX idx_model_versions_approved
ON model_versions(approved, approval_state);

-- ============================================================
-- 8. MODEL APPROVALS
-- ============================================================

CREATE TABLE model_approvals (
    approval_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    model_id BIGINT NOT NULL
        REFERENCES model_versions(model_id),
    reviewer_id BIGINT NOT NULL REFERENCES users(user_id),
    decision approval_status NOT NULL,
    comments TEXT,
    decided_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (model_id, reviewer_id)
);

CREATE INDEX idx_model_approvals_model
ON model_approvals(model_id, decision);

-- ============================================================
-- 9. INFERENCE RUNS
-- ============================================================

CREATE TABLE inference_runs (
    run_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    project_id BIGINT NOT NULL,
    model_id BIGINT NOT NULL,
    dataset_id BIGINT NOT NULL,
    initiated_by BIGINT NOT NULL REFERENCES users(user_id),
    status run_status NOT NULL DEFAULT 'QUEUED',
    started_at TIMESTAMPTZ,
    completed_at TIMESTAMPTZ,
    inference_device VARCHAR(30) NOT NULL CHECK (
        inference_device IN (
            'CPU',
            'GPU',
            'TPU',
            'EDGE_NPU'
        )
    ),
    batch_size INTEGER NOT NULL DEFAULT 1 CHECK (batch_size > 0),
    inference_time_ms DOUBLE PRECISION CHECK (
        inference_time_ms IS NULL OR inference_time_ms >= 0
    ),
    error_code VARCHAR(80),
    error_message TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,

    FOREIGN KEY (model_id, project_id)
        REFERENCES model_versions(model_id, project_id),

    FOREIGN KEY (dataset_id, project_id)
        REFERENCES datasets(dataset_id, project_id),

    CHECK (
        (status = 'RUNNING' AND started_at IS NOT NULL
            AND completed_at IS NULL)
        OR
        (status = 'COMPLETED' AND started_at IS NOT NULL
            AND completed_at IS NOT NULL
            AND completed_at >= started_at)
        OR
        (status IN ('QUEUED', 'FAILED', 'CANCELLED'))
    ),

    UNIQUE (run_id, model_id),
    UNIQUE (run_id, dataset_id)
);

CREATE INDEX idx_runs_status_created
ON inference_runs(status, created_at DESC);

CREATE INDEX idx_runs_model
ON inference_runs(model_id, created_at DESC);

-- ============================================================
-- 10. DETECTION RESULTS
-- ============================================================

CREATE TABLE detection_results (
    detection_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    run_id BIGINT NOT NULL REFERENCES inference_runs(run_id),
    image_id BIGINT NOT NULL REFERENCES image_assets(image_id),
    class_id BIGINT NOT NULL REFERENCES object_classes(class_id),

    x1 DOUBLE PRECISION NOT NULL,
    y1 DOUBLE PRECISION NOT NULL,
    x2 DOUBLE PRECISION NOT NULL,
    y2 DOUBLE PRECISION NOT NULL,

    confidence DOUBLE PRECISION NOT NULL CHECK (
        confidence >= 0 AND confidence <= 1
    ),

    objectness DOUBLE PRECISION NOT NULL CHECK (
        objectness >= 0 AND objectness <= 1
    ),

    detection_source VARCHAR(30) NOT NULL CHECK (
        detection_source IN (
            'YOLO',
            'FASTER_RCNN',
            'MASK_RCNN'
        )
    ),

    CHECK (
        x2 > x1 AND y2 > y1
    )
);

CREATE INDEX idx_detection_run_confidence
ON detection_results(run_id, confidence DESC);

CREATE INDEX idx_detection_image_class
ON detection_results(image_id, class_id);

-- ============================================================
-- 11. FASTER R-CNN REGION PROPOSALS
-- ============================================================

CREATE TABLE region_proposals (
    proposal_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    run_id BIGINT NOT NULL REFERENCES inference_runs(run_id),
    image_id BIGINT NOT NULL REFERENCES image_assets(image_id),
    anchor_id INTEGER NOT NULL CHECK (anchor_id >= 0),
    x1 DOUBLE PRECISION NOT NULL,
    y1 DOUBLE PRECISION NOT NULL,
    x2 DOUBLE PRECISION NOT NULL,
    y2 DOUBLE PRECISION NOT NULL,
    objectness DOUBLE PRECISION NOT NULL CHECK (
        objectness >= 0 AND objectness <= 1
    ),
    retained_after_nms BOOLEAN NOT NULL DEFAULT FALSE,

    CHECK (x2 > x1 AND y2 > y1),
    UNIQUE (run_id, image_id, anchor_id)
);

CREATE INDEX idx_proposals_run_score
ON region_proposals(run_id, objectness DESC);

-- ============================================================
-- 12. SEGMENTATION RESULTS
-- ============================================================

CREATE TABLE segmentation_results (
    segmentation_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    run_id BIGINT NOT NULL REFERENCES inference_runs(run_id),
    image_id BIGINT NOT NULL REFERENCES image_assets(image_id),
    class_id BIGINT NOT NULL REFERENCES object_classes(class_id),
    segmentation_mode task_type NOT NULL CHECK (
        segmentation_mode IN (
            'SEMANTIC_SEGMENTATION',
            'INSTANCE_SEGMENTATION'
        )
    ),
    mask_storage_key VARCHAR(500) NOT NULL,
    pixel_count BIGINT NOT NULL CHECK (pixel_count > 0),
    instance_number INTEGER CHECK (
        instance_number IS NULL OR instance_number >= 0
    ),
    confidence DOUBLE PRECISION CHECK (
        confidence IS NULL OR
        (confidence >= 0 AND confidence <= 1)
    ),
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,

    CHECK (
        segmentation_mode <> 'INSTANCE_SEGMENTATION'
        OR instance_number IS NOT NULL
    )
);

CREATE INDEX idx_segmentation_run_image
ON segmentation_results(run_id, image_id);

CREATE INDEX idx_segmentation_class_mode
ON segmentation_results(class_id, segmentation_mode);

-- ============================================================
-- 13. EVALUATION METRICS
-- ============================================================

CREATE TABLE evaluation_metrics (
    metric_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    run_id BIGINT NOT NULL REFERENCES inference_runs(run_id),
    metric_name VARCHAR(80) NOT NULL,
    class_id BIGINT REFERENCES object_classes(class_id),
    metric_value DOUBLE PRECISION NOT NULL CHECK (
        metric_value >= 0 AND metric_value <= 1
    ),
    evaluation_threshold DOUBLE PRECISION CHECK (
        evaluation_threshold IS NULL OR
        (
            evaluation_threshold >= 0
            AND evaluation_threshold <= 1
        )
    ),
    sample_count BIGINT NOT NULL CHECK (sample_count >= 0),
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,

    UNIQUE (run_id, metric_name, class_id)
);

CREATE INDEX idx_evaluation_run_metric
ON evaluation_metrics(run_id, metric_name);

-- ============================================================
-- 14. AUDIT LOG
-- ============================================================

CREATE TABLE audit_log (
    audit_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    entity_type VARCHAR(60) NOT NULL,
    entity_id BIGINT NOT NULL,
    action VARCHAR(50) NOT NULL,
    actor_id BIGINT REFERENCES users(user_id),
    details JSONB NOT NULL DEFAULT '{}'::JSONB,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX idx_audit_entity
ON audit_log(entity_type, entity_id, created_at DESC);

CREATE INDEX idx_audit_details
ON audit_log USING GIN(details);

-- ============================================================
-- 15. VALIDATION FUNCTION FOR DETECTION COORDINATES
-- ============================================================

CREATE OR REPLACE FUNCTION validate_detection_coordinates()
RETURNS TRIGGER
LANGUAGE plpgsql
AS $$
DECLARE
    image_width INTEGER;
    image_height INTEGER;
BEGIN
    SELECT width, height
    INTO image_width, image_height
    FROM image_assets
    WHERE image_id = NEW.image_id;

    IF NOT FOUND THEN
        RAISE EXCEPTION 'Image % does not exist', NEW.image_id;
    END IF;

    IF (
        NEW.x1 < 0 OR NEW.y1 < 0
        OR NEW.x2 > image_width
        OR NEW.y2 > image_height
    ) THEN
        RAISE EXCEPTION
            'Detection coordinates exceed image boundaries';
    END IF;

    RETURN NEW;
END;
$$;

CREATE TRIGGER trg_validate_detection_coordinates
BEFORE INSERT OR UPDATE ON detection_results
FOR EACH ROW
EXECUTE FUNCTION validate_detection_coordinates();

-- ============================================================
-- 16. IMAGE DATASET CONSISTENCY
-- ============================================================

CREATE OR REPLACE FUNCTION validate_annotation_class()
RETURNS TRIGGER
LANGUAGE plpgsql
AS $$
DECLARE
    annotation_project BIGINT;
    class_project BIGINT;
    image_width INTEGER;
    image_height INTEGER;
BEGIN
    SELECT d.project_id, i.width, i.height
    INTO annotation_project, image_width, image_height
    FROM image_assets i
    JOIN datasets d ON d.dataset_id = i.dataset_id
    WHERE i.image_id = NEW.image_id;

    IF NOT FOUND THEN
        RAISE EXCEPTION 'Annotation image does not exist';
    END IF;

    SELECT project_id
    INTO class_project
    FROM object_classes
    WHERE class_id = NEW.class_id;

    IF class_project IS DISTINCT FROM annotation_project THEN
        RAISE EXCEPTION
            'Annotation class belongs to another project';
    END IF;

    IF NEW.annotation_kind = 'BOUNDING_BOX' THEN
        IF (
            NEW.x1 < 0 OR NEW.y1 < 0
            OR NEW.x2 > image_width
            OR NEW.y2 > image_height
        ) THEN
            RAISE EXCEPTION
                'Annotation bounding box exceeds image dimensions';
        END IF;
    END IF;

    RETURN NEW;
END;
$$;

CREATE TRIGGER trg_validate_annotation_class
BEFORE INSERT OR UPDATE ON annotations
FOR EACH ROW
EXECUTE FUNCTION validate_annotation_class();

-- ============================================================
-- 17. MODEL APPROVAL SYNCHRONIZATION
-- ============================================================

CREATE OR REPLACE FUNCTION synchronize_model_approval()
RETURNS TRIGGER
LANGUAGE plpgsql
AS $$
BEGIN
    UPDATE model_versions
    SET
        approval_state = NEW.decision,
        approved = (NEW.decision = 'APPROVED')
    WHERE model_id = NEW.model_id;

    INSERT INTO audit_log (
        entity_type,
        entity_id,
        action,
        actor_id,
        details
    )
    VALUES (
        'MODEL',
        NEW.model_id,
        'APPROVAL_' || NEW.decision::TEXT,
        NEW.reviewer_id,
        jsonb_build_object(
            'approval_id', NEW.approval_id,
            'comments', NEW.comments
        )
    );

    RETURN NEW;
END;
$$;

CREATE TRIGGER trg_synchronize_model_approval
AFTER INSERT OR UPDATE ON model_approvals
FOR EACH ROW
EXECUTE FUNCTION synchronize_model_approval();

-- ============================================================
-- 18. RUN STATUS TRANSITION VALIDATION
-- ============================================================

CREATE OR REPLACE FUNCTION validate_run_transition()
RETURNS TRIGGER
LANGUAGE plpgsql
AS $$
BEGIN
    IF OLD.status IN ('COMPLETED', 'FAILED', 'CANCELLED')
       AND NEW.status <> OLD.status THEN
        RAISE EXCEPTION
            'Terminal inference run cannot change state';
    END IF;

    IF OLD.status = 'QUEUED' AND NEW.status NOT IN (
        'QUEUED',
        'RUNNING',
        'CANCELLED',
        'FAILED'
    ) THEN
        RAISE EXCEPTION 'Invalid queued-run transition';
    END IF;

    IF OLD.status = 'RUNNING' AND NEW.status NOT IN (
        'RUNNING',
        'COMPLETED',
        'FAILED',
        'CANCELLED'
    ) THEN
        RAISE EXCEPTION 'Invalid running-run transition';
    END IF;

    IF NEW.status = 'RUNNING' AND NEW.started_at IS NULL THEN
        NEW.started_at := CURRENT_TIMESTAMP;
    END IF;

    IF NEW.status IN ('COMPLETED', 'FAILED', 'CANCELLED') THEN
        NEW.completed_at := COALESCE(
            NEW.completed_at,
            CURRENT_TIMESTAMP
        );
    END IF;

    RETURN NEW;
END;
$$;

CREATE TRIGGER trg_validate_run_transition
BEFORE UPDATE ON inference_runs
FOR EACH ROW
EXECUTE FUNCTION validate_run_transition();

-- ============================================================
-- 19. MODEL ELIGIBILITY FUNCTION
-- ============================================================

CREATE OR REPLACE FUNCTION is_model_eligible(
    requested_model_id BIGINT
)
RETURNS BOOLEAN
LANGUAGE sql
STABLE
AS $$
    SELECT
        mv.approved
        AND mv.approval_state = 'APPROVED'
        AND EXISTS (
            SELECT 1
            FROM users u
            WHERE u.user_id = mv.created_by
              AND u.active = TRUE
        )
    FROM model_versions mv
    WHERE mv.model_id = requested_model_id;
$$;

-- ============================================================
-- 20. INFERENCE RUN CREATION PROCEDURE
-- ============================================================

CREATE OR REPLACE PROCEDURE create_inference_run(
    p_project_id BIGINT,
    p_model_id BIGINT,
    p_dataset_id BIGINT,
    p_user_id BIGINT,
    p_device VARCHAR,
    p_batch_size INTEGER
)
LANGUAGE plpgsql
AS $$
BEGIN
    IF NOT EXISTS (
        SELECT 1
        FROM users
        WHERE user_id = p_user_id
          AND active = TRUE
    ) THEN
        RAISE EXCEPTION 'Inactive or unknown user';
    END IF;

    IF NOT is_model_eligible(p_model_id) THEN
        RAISE EXCEPTION 'Model is not approved for inference';
    END IF;

    IF NOT EXISTS (
        SELECT 1
        FROM model_versions
        WHERE model_id = p_model_id
          AND project_id = p_project_id
    ) THEN
        RAISE EXCEPTION 'Model belongs to another project';
    END IF;

    IF NOT EXISTS (
        SELECT 1
        FROM datasets
        WHERE dataset_id = p_dataset_id
          AND project_id = p_project_id
    ) THEN
        RAISE EXCEPTION 'Dataset belongs to another project';
    END IF;

    IF p_batch_size <= 0 THEN
        RAISE EXCEPTION 'Batch size must be positive';
    END IF;

    INSERT INTO inference_runs (
        project_id,
        model_id,
        dataset_id,
        initiated_by,
        status,
        inference_device,
        batch_size
    )
    VALUES (
        p_project_id,
        p_model_id,
        p_dataset_id,
        p_user_id,
        'QUEUED',
        p_device,
        p_batch_size
    );
END;
$$;

-- ============================================================
-- 21. SAMPLE ORGANIZATION DATA
-- ============================================================

INSERT INTO organizations (organization_name)
VALUES
    ('Vision Research Laboratory'),
    ('Autonomous Systems Group');

INSERT INTO users (
    organization_id,
    username,
    email,
    role
)
VALUES
    (1, 'cv_admin', 'admin@example.org', 'ADMIN'),
    (1, 'researcher_01', 'researcher@example.org', 'RESEARCHER'),
    (1, 'annotator_01', 'annotator@example.org', 'ANNOTATOR'),
    (1, 'evaluator_01', 'evaluator@example.org', 'EVALUATOR'),
    (1, 'auditor_01', 'auditor@example.org', 'AUDITOR');

-- ============================================================
-- 22. SAMPLE PROJECT
-- ============================================================

INSERT INTO projects (
    organization_id,
    project_name,
    description,
    task,
    created_by
)
VALUES (
    1,
    'Urban Object Detection',
    'Road-user detection and segmentation benchmark.',
    'MULTITASK',
    1
);

-- ============================================================
-- 23. SAMPLE DATASETS
-- ============================================================

INSERT INTO datasets (
    project_id,
    dataset_name,
    version,
    split_name,
    license_name,
    image_count
)
VALUES
    (1, 'UrbanVision', '1.0', 'TRAIN', 'CC BY 4.0', 1000),
    (1, 'UrbanVision', '1.0', 'VALIDATION', 'CC BY 4.0', 200),
    (1, 'UrbanVision', '1.0', 'TEST', 'CC BY 4.0', 200);

-- ============================================================
-- 24. SAMPLE IMAGES
-- ============================================================

INSERT INTO image_assets (
    dataset_id,
    storage_key,
    content_sha256,
    width,
    height,
    channels,
    file_size_bytes,
    mime_type
)
VALUES
    (
        1,
        'urban/train/image001.jpg',
        repeat('a', 64),
        640,
        480,
        3,
        120000,
        'image/jpeg'
    ),
    (
        2,
        'urban/validation/image001.jpg',
        repeat('b', 64),
        640,
        480,
        3,
        118000,
        'image/jpeg'
    ),
    (
        3,
        'urban/test/image001.jpg',
        repeat('c', 64),
        1280,
        720,
        3,
        230000,
        'image/jpeg'
    );

-- ============================================================
-- 25. OBJECT TAXONOMY
-- ============================================================

INSERT INTO object_classes (
    project_id,
    class_name,
    class_index,
    color_hex
)
VALUES
    (1, 'person', 0, '#FF0000'),
    (1, 'vehicle', 1, '#00FF00'),
    (1, 'road', 2, '#0000FF');

-- ============================================================
-- 26. ANNOTATION RECORDS
-- ============================================================

INSERT INTO annotations (
    image_id,
    class_id,
    annotation_kind,
    x1,
    y1,
    x2,
    y2,
    annotated_by,
    reviewed
)
VALUES
    (1, 1, 'BOUNDING_BOX', 20, 20, 150, 150, 3, TRUE),
    (1, 2, 'BOUNDING_BOX', 200, 50, 300, 180, 3, TRUE);

INSERT INTO annotations (
    image_id,
    class_id,
    annotation_kind,
    mask_storage_key,
    annotated_by,
    reviewed
)
VALUES
    (1, 3, 'SEMANTIC_MASK', 'masks/road.png', 3, TRUE);

INSERT INTO annotations (
    image_id,
    class_id,
    annotation_kind,
    mask_storage_key,
    instance_number,
    annotated_by,
    reviewed
)
VALUES
    (1, 1, 'INSTANCE_MASK', 'masks/person_1.png', 1, 3, TRUE);

-- ============================================================
-- 27. MODEL REGISTRY
-- ============================================================

INSERT INTO model_versions (
    project_id,
    model_name,
    version,
    family,
    task,
    input_width,
    input_height,
    confidence_threshold,
    nms_threshold,
    maximum_detections,
    weights_sha256,
    created_by
)
VALUES
    (
        1,
        'YOLO-Urban',
        '1.0',
        'YOLO',
        'OBJECT_DETECTION',
        640,
        640,
        0.25,
        0.45,
        100,
        repeat('d', 64),
        2
    ),
    (
        1,
        'Faster-RCNN-Urban',
        '1.0',
        'FASTER_RCNN',
        'OBJECT_DETECTION',
        800,
        800,
        0.30,
        0.70,
        100,
        repeat('e', 64),
        2
    ),
    (
        1,
        'Mask-RCNN-Urban',
        '1.0',
        'MASK_RCNN',
        'INSTANCE_SEGMENTATION',
        800,
        800,
        0.30,
        0.50,
        100,
        repeat('f', 64),
        2
    );

-- ============================================================
-- 28. MODEL APPROVALS
-- ============================================================

INSERT INTO model_approvals (
    model_id,
    reviewer_id,
    decision,
    comments
)
VALUES
    (1, 4, 'APPROVED', 'Detection validation passed'),
    (2, 4, 'APPROVED', 'Proposal quality accepted'),
    (3, 4, 'PENDING', 'Awaiting mask evaluation');

-- ============================================================
-- 29. VALID INFERENCE RUN
-- ============================================================

CALL create_inference_run(
    1,
    1,
    1,
    2,
    'GPU',
    16
);

UPDATE inference_runs
SET status = 'RUNNING'
WHERE run_id = 1;

-- ============================================================
-- 30. YOLO DETECTION RESULTS
-- ============================================================

INSERT INTO detection_results (
    run_id,
    image_id,
    class_id,
    x1,
    y1,
    x2,
    y2,
    confidence,
    objectness,
    detection_source
)
VALUES
    (
        1, 1, 1,
        20, 20, 150, 150,
        0.96, 0.98, 'YOLO'
    ),
    (
        1, 1, 2,
        200, 50, 300, 180,
        0.91, 0.95, 'YOLO'
    );

-- ============================================================
-- 31. FASTER R-CNN REGION PROPOSALS
-- ============================================================

INSERT INTO region_proposals (
    run_id,
    image_id,
    anchor_id,
    x1,
    y1,
    x2,
    y2,
    objectness,
    retained_after_nms
)
VALUES
    (1, 1, 0, 20, 20, 150, 150, 0.98, TRUE),
    (1, 1, 1, 22, 22, 148, 148, 0.72, FALSE),
    (1, 1, 2, 200, 50, 300, 180, 0.95, TRUE);

-- ============================================================
-- 32. SEGMENTATION OUTPUT
-- ============================================================

INSERT INTO segmentation_results (
    run_id,
    image_id,
    class_id,
    segmentation_mode,
    mask_storage_key,
    pixel_count,
    confidence
)
VALUES
    (
        1, 1, 3,
        'SEMANTIC_SEGMENTATION',
        'output/semantic_road.png',
        12000,
        0.94
    ),
    (
        1, 1, 1,
        'INSTANCE_SEGMENTATION',
        'output/person_instance_1.png',
        2500,
        0.91
    );

-- ============================================================
-- 33. EVALUATION RESULTS
-- ============================================================

INSERT INTO evaluation_metrics (
    run_id,
    metric_name,
    class_id,
    metric_value,
    evaluation_threshold,
    sample_count
)
VALUES
    (1, 'PRECISION', NULL, 0.94, 0.50, 200),
    (1, 'RECALL', NULL, 0.91, 0.50, 200),
    (1, 'F1_SCORE', NULL, 0.925, 0.50, 200),
    (1, 'MAP_50', NULL, 0.89, 0.50, 200),
    (1, 'MEAN_IOU', NULL, 0.86, NULL, 200),
    (1, 'DICE', 3, 0.92, NULL, 200);

UPDATE inference_runs
SET
    status = 'COMPLETED',
    completed_at = CURRENT_TIMESTAMP,
    inference_time_ms = 42.5
WHERE run_id = 1;

-- ============================================================
-- 34. SAMPLE FAILURE CASE
-- ============================================================

INSERT INTO inference_runs (
    project_id,
    model_id,
    dataset_id,
    initiated_by,
    status,
    inference_device,
    batch_size
)
VALUES (
    1,
    1,
    1,
    2,
    'QUEUED',
    'GPU',
    8
);

UPDATE inference_runs
SET
    status = 'FAILED',
    error_code = 'OUT_OF_MEMORY',
    error_message = 'GPU memory allocation failed'
WHERE run_id = 2;

-- ============================================================
-- 35. AUDIT RECORDS
-- ============================================================

INSERT INTO audit_log (
    entity_type,
    entity_id,
    action,
    actor_id,
    details
)
VALUES
    (
        'INFERENCE_RUN',
        1,
        'INFERENCE_COMPLETED',
        2,
        '{"model":"YOLO-Urban","device":"GPU"}'
    ),
    (
        'INFERENCE_RUN',
        2,
        'INFERENCE_FAILED',
        2,
        '{"error":"OUT_OF_MEMORY"}'
    );

-- ============================================================
-- 36. DETECTION RETRIEVAL VIEW
-- ============================================================

CREATE OR REPLACE VIEW detection_report AS
SELECT
    r.run_id,
    r.status,
    p.project_name,
    mv.model_name,
    mv.family,
    i.image_id,
    i.storage_key,
    c.class_name,
    d.x1,
    d.y1,
    d.x2,
    d.y2,
    d.confidence,
    d.objectness,
    d.detection_source
FROM detection_results d
JOIN inference_runs r ON r.run_id = d.run_id
JOIN model_versions mv ON mv.model_id = r.model_id
JOIN projects p ON p.project_id = r.project_id
JOIN image_assets i ON i.image_id = d.image_id
JOIN object_classes c ON c.class_id = d.class_id;

-- ============================================================
-- 37. SEGMENTATION REPORT VIEW
-- ============================================================

CREATE OR REPLACE VIEW segmentation_report AS
SELECT
    s.segmentation_id,
    s.run_id,
    s.image_id,
    c.class_name,
    s.segmentation_mode,
    s.mask_storage_key,
    s.pixel_count,
    s.instance_number,
    s.confidence
FROM segmentation_results s
JOIN object_classes c ON c.class_id = s.class_id;

-- ============================================================
-- 38. MODEL PERFORMANCE REPORT
-- ============================================================

CREATE OR REPLACE VIEW model_performance_report AS
SELECT
    mv.model_id,
    mv.model_name,
    mv.family,
    mv.version,
    COUNT(DISTINCT r.run_id) AS total_runs,
    COUNT(DISTINCT r.run_id) FILTER (
        WHERE r.status = 'COMPLETED'
    ) AS successful_runs,
    COUNT(DISTINCT r.run_id) FILTER (
        WHERE r.status = 'FAILED'
    ) AS failed_runs,
    ROUND(
        AVG(r.inference_time_ms)::NUMERIC,
        3
    ) AS average_inference_ms
FROM model_versions mv
LEFT JOIN inference_runs r ON r.model_id = mv.model_id
GROUP BY
    mv.model_id,
    mv.model_name,
    mv.family,
    mv.version;

-- ============================================================
-- 39. CLASS-LEVEL DETECTION AGGREGATION
-- ============================================================

SELECT
    c.class_name,
    COUNT(d.detection_id) AS detection_count,
    ROUND(AVG(d.confidence)::NUMERIC, 4) AS average_confidence,
    ROUND(MAX(d.confidence)::NUMERIC, 4) AS maximum_confidence,
    ROUND(MIN(d.confidence)::NUMERIC, 4) AS minimum_confidence
FROM detection_results d
JOIN object_classes c ON c.class_id = d.class_id
GROUP BY c.class_name
ORDER BY detection_count DESC;

-- ============================================================
-- 40. FASTER R-CNN PROPOSAL ANALYSIS
-- ============================================================

SELECT
    run_id,
    COUNT(*) AS generated_proposals,
    COUNT(*) FILTER (
        WHERE retained_after_nms
    ) AS retained_proposals,
    ROUND(
        AVG(objectness)::NUMERIC,
        4
    ) AS average_objectness
FROM region_proposals
GROUP BY run_id;

-- ============================================================
-- 41. SEMANTIC AND INSTANCE SEGMENTATION AGGREGATION
-- ============================================================

SELECT
    segmentation_mode,
    COUNT(*) AS output_count,
    SUM(pixel_count) AS total_segmented_pixels,
    COUNT(DISTINCT image_id) AS processed_images
FROM segmentation_results
GROUP BY segmentation_mode;

-- ============================================================
-- 42. MODEL ELIGIBILITY REPORT
-- ============================================================

SELECT
    model_id,
    model_name,
    family,
    approved,
    approval_state,
    is_model_eligible(model_id) AS eligible_for_inference
FROM model_versions
ORDER BY model_id;

-- ============================================================
-- 43. INFERENCE FAILURE REPORT
-- ============================================================

SELECT
    run_id,
    model_id,
    status,
    error_code,
    error_message,
    created_at
FROM inference_runs
WHERE status = 'FAILED'
ORDER BY created_at DESC;

-- ============================================================
-- 44. COMMON TABLE EXPRESSION: TOP DETECTIONS
-- ============================================================

WITH ranked_detections AS (
    SELECT
        d.detection_id,
        d.run_id,
        c.class_name,
        d.confidence,
        ROW_NUMBER() OVER (
            PARTITION BY d.run_id, d.class_id
            ORDER BY d.confidence DESC
        ) AS confidence_rank
    FROM detection_results d
    JOIN object_classes c ON c.class_id = d.class_id
)
SELECT
    detection_id,
    run_id,
    class_name,
    confidence
FROM ranked_detections
WHERE confidence_rank <= 5
ORDER BY run_id, class_name, confidence DESC;

-- ============================================================
-- 45. INFERENCE DEVICE PERFORMANCE
-- ============================================================

SELECT
    inference_device,
    COUNT(*) AS total_runs,
    ROUND(
        AVG(inference_time_ms)::NUMERIC,
        3
    ) AS average_latency_ms,
    ROUND(
        PERCENTILE_CONT(0.95)
        WITHIN GROUP (ORDER BY inference_time_ms)::NUMERIC,
        3
    ) AS p95_latency_ms
FROM inference_runs
WHERE status = 'COMPLETED'
  AND inference_time_ms IS NOT NULL
GROUP BY inference_device;

-- ============================================================
-- 46. DATASET ANNOTATION COMPLETENESS
-- ============================================================

SELECT
    d.dataset_id,
    d.dataset_name,
    COUNT(DISTINCT i.image_id) AS total_images,
    COUNT(DISTINCT a.image_id) AS annotated_images,
    COUNT(a.annotation_id) AS annotation_count,
    COUNT(a.annotation_id) FILTER (
        WHERE a.reviewed
    ) AS reviewed_annotations,
    CASE
        WHEN COUNT(DISTINCT i.image_id) = 0 THEN 0
        ELSE ROUND(
            100.0 * COUNT(DISTINCT a.image_id)
            / COUNT(DISTINCT i.image_id),
            2
        )
    END AS annotation_coverage_percent
FROM datasets d
LEFT JOIN image_assets i ON i.dataset_id = d.dataset_id
LEFT JOIN annotations a ON a.image_id = i.image_id
GROUP BY d.dataset_id, d.dataset_name;

-- ============================================================
-- 47. TRANSACTIONAL WORKFLOW EXAMPLE
-- ============================================================

SAVEPOINT before_run_completion;

UPDATE inference_runs
SET status = 'RUNNING'
WHERE run_id = 1
  AND status = 'COMPLETED';

-- The terminal-state trigger rejects the invalid transition.
-- The following block demonstrates recovery without aborting
-- the surrounding transaction.

DO $$
BEGIN
    BEGIN
        UPDATE inference_runs
        SET status = 'RUNNING'
        WHERE run_id = 1;

    EXCEPTION WHEN OTHERS THEN
        RAISE NOTICE
            'Expected terminal-state protection: %',
            SQLERRM;
    END;
END;
$$;

ROLLBACK TO SAVEPOINT before_run_completion;

-- ============================================================
-- 48. DATABASE INDEX REVIEW
-- ============================================================

SELECT
    schemaname,
    tablename,
    indexname,
    indexdef
FROM pg_indexes
WHERE schemaname = 'computer_vision'
ORDER BY tablename, indexname;

-- ============================================================
-- 49. FINAL DATABASE VALIDATION
-- ============================================================

DO $$
DECLARE
    detection_count BIGINT;
    proposal_count BIGINT;
    segmentation_count BIGINT;
    completed_count BIGINT;
BEGIN
    SELECT COUNT(*) INTO detection_count
    FROM detection_results;

    SELECT COUNT(*) INTO proposal_count
    FROM region_proposals;

    SELECT COUNT(*) INTO segmentation_count
    FROM segmentation_results;

    SELECT COUNT(*) INTO completed_count
    FROM inference_runs
    WHERE status = 'COMPLETED';

    IF detection_count < 1 THEN
        RAISE EXCEPTION 'Detection validation failed';
    END IF;

    IF proposal_count < 1 THEN
        RAISE EXCEPTION 'Proposal validation failed';
    END IF;

    IF segmentation_count < 1 THEN
        RAISE EXCEPTION 'Segmentation validation failed';
    END IF;

    IF completed_count < 1 THEN
        RAISE EXCEPTION 'Inference validation failed';
    END IF;

    RAISE NOTICE 'Computer vision database validation passed';
    RAISE NOTICE 'Detections: %', detection_count;
    RAISE NOTICE 'Proposals: %', proposal_count;
    RAISE NOTICE 'Segmentation outputs: %', segmentation_count;
    RAISE NOTICE 'Completed runs: %', completed_count;
END;
$$;

COMMIT;
