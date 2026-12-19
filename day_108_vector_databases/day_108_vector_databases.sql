/*
================================================================================
DAY 108: Vector Databases
Understand vector databases as storage and retrieval systems for dense embeddings, including similarity measures, approximate-nearest-neighbour indexes and metadata filters.

PostgreSQL 14+ unless this topic explicitly uses pgvector (Day 108 and Day 112).
The SQL models the topic's data structures and runs a compact query-based exercise.
It is independent from the Python, JavaScript, C++17 and Java implementations.
The scripts are repeatable and do not drop existing objects.
================================================================================
*/
CREATE EXTENSION IF NOT EXISTS vector;
CREATE SCHEMA IF NOT EXISTS day_108_vector_databases;
CREATE TABLE IF NOT EXISTS day_108_vector_databases.documents(
 document_id TEXT PRIMARY KEY, body TEXT NOT NULL, category TEXT NOT NULL,
 embedding VECTOR(4) NOT NULL, created_at TIMESTAMPTZ DEFAULT now()
);
INSERT INTO day_108_vector_databases.documents(document_id,body,category,embedding) VALUES
 ('doc-01','vector search retrieves semantic neighbours','engineering','[0.90,0.10,0,0]'),
 ('doc-02','image encoders map pixels to vectors','vision','[0.10,0.90,0,0]'),
 ('doc-03','nearest neighbour search ranks embeddings','engineering','[0.82,0.18,0.05,0]'),
 ('doc-04','reinforcement learning optimizes policies','research','[0,0.05,0.95,0]')
ON CONFLICT(document_id) DO UPDATE SET body=EXCLUDED.body,category=EXCLUDED.category,embedding=EXCLUDED.embedding;
CREATE INDEX IF NOT EXISTS idx_embedding_hnsw ON day_108_vector_databases.documents USING hnsw(embedding vector_cosine_ops);
-- Filter access/category before ranking. <=> is cosine distance; lower is closer.
SELECT document_id,body,1-(embedding <=> '[0.88,0.12,0.02,0]'::vector) AS cosine_similarity
FROM day_108_vector_databases.documents WHERE category='engineering'
ORDER BY embedding <=> '[0.88,0.12,0.02,0]'::vector LIMIT 2;
-- Index choice and filter selectivity must be benchmarked against recall and latency.
