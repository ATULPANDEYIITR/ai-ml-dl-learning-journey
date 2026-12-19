/*
================================================================================
DAY 118: Production AI
Understand how AI models are exposed through APIs and production serving systems, and how monitoring covers drift, latency, errors and scalability.

PostgreSQL 14+ unless this topic explicitly uses pgvector (Day 108 and Day 112).
The SQL models the topic's data structures and runs a compact query-based exercise.
It is independent from the Python, JavaScript, C++17 and Java implementations.
The scripts are repeatable and do not drop existing objects.
================================================================================
*/
CREATE SCHEMA IF NOT EXISTS day_118_production_ai;
CREATE TABLE IF NOT EXISTS day_118_production_ai.inference_requests(
 request_id TEXT PRIMARY KEY,model_version TEXT NOT NULL,feature_value DOUBLE PRECISION NOT NULL,
 prediction INTEGER NOT NULL CHECK(prediction IN (0,1)),probability DOUBLE PRECISION NOT NULL,
 latency_ms NUMERIC(10,2) NOT NULL,error BOOLEAN NOT NULL,drift_score DOUBLE PRECISION NOT NULL,
 created_at TIMESTAMPTZ DEFAULT now()
);
INSERT INTO day_118_production_ai.inference_requests(request_id,model_version,feature_value,prediction,probability,latency_ms,error,drift_score) VALUES
('r1','classifier-2.1',.2,0,.47,34,false,.10),
('r2','classifier-2.1',.8,1,.75,41,false,.18),
('r3','classifier-2.1',1.4,1,.88,125,false,.72),
('r4','classifier-2.1',.6,1,.65,51,false,.22)
ON CONFLICT(request_id) DO UPDATE SET latency_ms=EXCLUDED.latency_ms,drift_score=EXCLUDED.drift_score;
SELECT COUNT(*) requests,percentile_cont(.95) WITHIN GROUP(ORDER BY latency_ms) p95_latency_ms,
 AVG(error::int::numeric) error_rate,AVG(drift_score) mean_drift,
 CASE WHEN percentile_cont(.95) WITHIN GROUP(ORDER BY latency_ms)>100 OR AVG(drift_score)>.5 THEN 'ATTENTION' ELSE 'HEALTHY' END service_status
FROM day_118_production_ai.inference_requests;
SELECT * FROM day_118_production_ai.inference_requests ORDER BY created_at;
-- Drift is a diagnostic signal; check labels, calibration and business outcomes before rollback.
