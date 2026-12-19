/*
================================================================================
DAY 112: Multimodal AI
Understand systems that learn from and connect multiple data modalities, especially vision-language representations, image-text alignment and multimodal embeddings.

PostgreSQL 14+ unless this topic explicitly uses pgvector (Day 108 and Day 112).
The SQL models the topic's data structures and runs a compact query-based exercise.
It is independent from the Python, JavaScript, C++17 and Java implementations.
The scripts are repeatable and do not drop existing objects.
================================================================================
*/
CREATE EXTENSION IF NOT EXISTS vector;
CREATE SCHEMA IF NOT EXISTS day_112_multimodal_ai;
CREATE TABLE IF NOT EXISTS day_112_multimodal_ai.modal_embeddings(
 item_id TEXT PRIMARY KEY, modality TEXT NOT NULL CHECK(modality IN ('text','image','audio','video')),
 paired_item_id TEXT, embedding VECTOR(4) NOT NULL, description TEXT NOT NULL
);
INSERT INTO day_112_multimodal_ai.modal_embeddings VALUES
('caption-01','text','image-01','[0.80,0.10,0.20,0]','caption embedding'),
('image-01','image','caption-01','[0.75,0.15,0.25,0.05]','matching image embedding'),
('image-02','image',NULL,'[0,0.10,0.90,0.20]','unrelated image embedding')
ON CONFLICT(item_id) DO UPDATE SET embedding=EXCLUDED.embedding,paired_item_id=EXCLUDED.paired_item_id,description=EXCLUDED.description;
SELECT t.item_id AS text_id,i.item_id AS image_id,
 1-(t.embedding <=> i.embedding) AS shared_space_similarity
FROM day_112_multimodal_ai.modal_embeddings t CROSS JOIN day_112_multimodal_ai.modal_embeddings i
WHERE t.modality='text' AND i.modality='image'
ORDER BY t.embedding <=> i.embedding;
-- Contrastive training uses positive pairs and negative candidates; embeddings here are synthetic.
