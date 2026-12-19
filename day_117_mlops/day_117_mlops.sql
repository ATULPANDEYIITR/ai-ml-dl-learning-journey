/*
================================================================================
DAY 117: MLOps
Understand operational practices for model versioning, experiment tracking, reproducibility, model registries and controlled deployment.

PostgreSQL 14+ unless this topic explicitly uses pgvector (Day 108 and Day 112).
The SQL models the topic's data structures and runs a compact query-based exercise.
It is independent from the Python, JavaScript, C++17 and Java implementations.
The scripts are repeatable and do not drop existing objects.
================================================================================
*/
CREATE SCHEMA IF NOT EXISTS day_117_mlops;
CREATE TABLE IF NOT EXISTS day_117_mlops.experiment_runs(
 run_id TEXT PRIMARY KEY,dataset_version TEXT NOT NULL,code_revision TEXT NOT NULL,
 random_seed INTEGER NOT NULL,accuracy NUMERIC(6,4) NOT NULL,
 latency_ms NUMERIC(10,2) NOT NULL,artifact_sha256 TEXT NOT NULL,
 created_at TIMESTAMPTZ DEFAULT now()
);
INSERT INTO day_117_mlops.experiment_runs VALUES
('run-001','dataset-v3','7a12c9e',11,.9100,42,'abc001'),
('run-002','dataset-v3','7a12c9e',11,.9400,48,'abc002'),
('run-003','dataset-v2','1f90a2d',19,.9600,91,'abc003')
ON CONFLICT(run_id) DO UPDATE SET accuracy=EXCLUDED.accuracy,latency_ms=EXCLUDED.latency_ms;
CREATE TABLE IF NOT EXISTS day_117_mlops.model_registry(
 model_name TEXT NOT NULL,version INTEGER NOT NULL,run_id TEXT NOT NULL REFERENCES day_117_mlops.experiment_runs,
 stage TEXT NOT NULL CHECK(stage IN ('Candidate','Staging','Production','Archived')),
 PRIMARY KEY(model_name,version)
);
INSERT INTO day_117_mlops.model_registry
SELECT 'support-ticket-classifier',1,run_id,'Production' FROM day_117_mlops.experiment_runs
WHERE accuracy>=.93 AND latency_ms<=70
ORDER BY accuracy DESC,latency_ms ASC LIMIT 1
ON CONFLICT(model_name,version) DO UPDATE SET run_id=EXCLUDED.run_id,stage=EXCLUDED.stage;
SELECT r.*,m.model_name,m.version,m.stage FROM day_117_mlops.experiment_runs r
LEFT JOIN day_117_mlops.model_registry m USING(run_id) ORDER BY r.accuracy DESC;
-- Production promotion requires quality, latency, lineage and approval checks.
