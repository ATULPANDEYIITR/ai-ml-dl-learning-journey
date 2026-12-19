/*
================================================================================
DAY 120: Capstone + Research Roadmap
Build an end-to-end AI system covering data preparation, training, evaluation, deployment, monitoring and a structured research specialization roadmap.

PostgreSQL 14+ unless this topic explicitly uses pgvector (Day 108 and Day 112).
The SQL models the topic's data structures and runs a compact query-based exercise.
It is independent from the Python, JavaScript, C++17 and Java implementations.
The scripts are repeatable and do not drop existing objects.
================================================================================
*/
CREATE SCHEMA IF NOT EXISTS day_120_capstone_research_roadmap;
CREATE TABLE IF NOT EXISTS day_120_capstone_research_roadmap.dataset_rows(
 row_id INTEGER PRIMARY KEY,feature_value DOUBLE PRECISION NOT NULL,target_value DOUBLE PRECISION NOT NULL,
 split_name TEXT NOT NULL CHECK(split_name IN ('train','validation','test'))
);
INSERT INTO day_120_capstone_research_roadmap.dataset_rows VALUES
(1,0,.9,'train'),(2,1,3.1,'train'),(3,2,5.0,'train'),(4,3,6.9,'train'),(5,4,9.1,'train'),(6,5,11.0,'train'),
(7,6,13.1,'validation'),(8,7,14.9,'validation'),(9,8,17.0,'test'),(10,9,19.1,'test')
ON CONFLICT(row_id) DO UPDATE SET feature_value=EXCLUDED.feature_value,target_value=EXCLUDED.target_value,split_name=EXCLUDED.split_name;
CREATE TABLE IF NOT EXISTS day_120_capstone_research_roadmap.model_evaluations(
 model_version TEXT PRIMARY KEY,algorithm TEXT NOT NULL,train_rmse NUMERIC NOT NULL,
 validation_rmse NUMERIC NOT NULL,test_rmse NUMERIC NOT NULL,artifact_sha256 TEXT NOT NULL,
 deployment_status TEXT NOT NULL CHECK(deployment_status IN ('APPROVED','REJECTED'))
);
INSERT INTO day_120_capstone_research_roadmap.model_evaluations VALUES('linear-baseline-1','linear regression',.08,.12,.09,'sample-sha256', 'APPROVED')
ON CONFLICT(model_version) DO UPDATE SET train_rmse=EXCLUDED.train_rmse,validation_rmse=EXCLUDED.validation_rmse,test_rmse=EXCLUDED.test_rmse,deployment_status=EXCLUDED.deployment_status;
CREATE TABLE IF NOT EXISTS day_120_capstone_research_roadmap.research_tasks(
 task_id INTEGER PRIMARY KEY,stage TEXT NOT NULL,task TEXT NOT NULL,status TEXT NOT NULL
);
INSERT INTO day_120_capstone_research_roadmap.research_tasks VALUES
(1,'Question','Define a falsifiable research question','Planned'),
(2,'Baseline','Reproduce a simple baseline','Planned'),
(3,'Experiment','Run controlled experiments with fixed seeds','Planned'),
(4,'Evaluation','Report held-out metrics and uncertainty','Planned'),
(5,'Reproduction','Document environment and reproduce results','Planned'),
(6,'Communication','Publish methods, code and limitations','Planned')
ON CONFLICT(task_id) DO UPDATE SET task=EXCLUDED.task,status=EXCLUDED.status;
SELECT * FROM day_120_capstone_research_roadmap.dataset_rows ORDER BY row_id;
SELECT * FROM day_120_capstone_research_roadmap.model_evaluations;
SELECT * FROM day_120_capstone_research_roadmap.research_tasks ORDER BY task_id;
