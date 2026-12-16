/*
============================================================
RETRIEVAL-AUGMENTED GENERATION (RAG)
PostgreSQL 15+ with pgvector extension

Capabilities:
1. Document storage
2. Document chunking
3. Feature-hashing embeddings
4. Vector normalization
5. Cosine-distance retrieval
6. Context selection
7. Grounded extractive answer generation

Requirements:
- PostgreSQL 15+
- pgvector extension
============================================================
*/

CREATE EXTENSION IF NOT EXISTS vector;

-- =========================================================
-- 1. SCHEMA
-- =========================================================

CREATE SCHEMA IF NOT EXISTS rag;

SET search_path TO rag, public;

CREATE TABLE IF NOT EXISTS documents (
    document_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    external_id VARCHAR(200) NOT NULL UNIQUE,
    content TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,

    CONSTRAINT valid_external_id
        CHECK (
            length(trim(external_id)) BETWEEN 1 AND 200
        ),

    CONSTRAINT valid_document_content
        CHECK (
            length(trim(content)) BETWEEN 1 AND 1000000
            AND position(chr(0) IN content) = 0
        )
);

CREATE TABLE IF NOT EXISTS document_chunks (
    chunk_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    document_id BIGINT NOT NULL
        REFERENCES documents(document_id)
        ON DELETE CASCADE,

    chunk_number INTEGER NOT NULL,

    chunk_text TEXT NOT NULL,

    embedding VECTOR(128) NOT NULL,

    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,

    CONSTRAINT unique_document_chunk
        UNIQUE(document_id, chunk_number),

    CONSTRAINT valid_chunk_number
        CHECK (chunk_number >= 0),

    CONSTRAINT valid_chunk_text
        CHECK (length(trim(chunk_text)) > 0)
);

CREATE INDEX IF NOT EXISTS idx_rag_document_id
ON document_chunks(document_id);

CREATE INDEX IF NOT EXISTS idx_rag_embedding
ON document_chunks
USING hnsw (embedding vector_cosine_ops);

-- =========================================================
-- 2. TOKENIZATION
-- =========================================================

CREATE OR REPLACE FUNCTION rag.tokenize(
    input_text TEXT
)
RETURNS TEXT[]
LANGUAGE SQL
IMMUTABLE
STRICT
AS $$
    SELECT COALESCE(
        array_agg(token),
        ARRAY[]::TEXT[]
    )
    FROM regexp_matches(
        lower(input_text),
        '[a-z0-9_]+',
        'g'
    ) AS matches(token);
$$;

-- =========================================================
-- 3. EMBEDDING GENERATION
--
-- Uses deterministic MD5-based feature hashing.
-- This is a lightweight demonstration embedding,
-- not a substitute for a trained semantic embedding model.
-- =========================================================

CREATE OR REPLACE FUNCTION rag.embed(
    input_text TEXT
)
RETURNS VECTOR(128)
LANGUAGE plpgsql
IMMUTABLE
STRICT
AS $$
DECLARE
    tokens TEXT[];
    token TEXT;

    embedding_values DOUBLE PRECISION[];

    hash_value TEXT;
    bucket INTEGER;
    sign_value DOUBLE PRECISION;

    magnitude DOUBLE PRECISION := 0;
    vector_text TEXT;

    i INTEGER;
BEGIN
    IF length(input_text) > 1000000 THEN
        RAISE EXCEPTION 'Input exceeds maximum length';
    END IF;

    embedding_values := array_fill(
        0.0::DOUBLE PRECISION,
        ARRAY[128]
    );

    tokens := rag.tokenize(input_text);

    FOREACH token IN ARRAY tokens LOOP

        hash_value := md5(token);

        bucket := (
            (
                (
                    get_byte(
                        decode(substr(hash_value, 1, 2), 'hex'),
                        0
                    ) * 256
                )
                +
                get_byte(
                    decode(substr(hash_value, 3, 2), 'hex'),
                    0
                )
            ) % 128
        ) + 1;

        sign_value := CASE
            WHEN get_byte(
                decode(substr(hash_value, 5, 2), 'hex'),
                0
            ) % 2 = 0
            THEN 1.0
            ELSE -1.0
        END;

        embedding_values[bucket] :=
            embedding_values[bucket] + sign_value;

    END LOOP;

    FOR i IN 1..128 LOOP
        magnitude := magnitude +
            embedding_values[i] * embedding_values[i];
    END LOOP;

    magnitude := sqrt(magnitude);

    IF magnitude > 0 THEN
        FOR i IN 1..128 LOOP
            embedding_values[i] :=
                embedding_values[i] / magnitude;
        END LOOP;
    END IF;

    SELECT '[' || string_agg(
        embedding_values[i]::TEXT,
        ','
        ORDER BY i
    ) || ']'
    INTO vector_text
    FROM generate_series(1, 128) AS series(i);

    RETURN vector_text::VECTOR(128);
END;
$$;

-- =========================================================
-- 4. DOCUMENT INSERTION AND CHUNKING
-- =========================================================

CREATE OR REPLACE FUNCTION rag.add_document(
    p_external_id TEXT,
    p_content TEXT,
    p_chunk_size INTEGER DEFAULT 80,
    p_overlap INTEGER DEFAULT 15
)
RETURNS BIGINT
LANGUAGE plpgsql
AS $$
DECLARE
    new_document_id BIGINT;

    words TEXT[];
    word_count INTEGER;

    step_size INTEGER;
    start_position INTEGER;

    current_chunk TEXT;
    current_number INTEGER := 0;
BEGIN
    IF p_external_id IS NULL
       OR length(trim(p_external_id)) = 0
       OR length(p_external_id) > 200 THEN

        RAISE EXCEPTION 'Invalid document ID';
    END IF;

    IF p_content IS NULL
       OR length(trim(p_content)) = 0
       OR length(p_content) > 1000000
       OR position(chr(0) IN p_content) > 0 THEN

        RAISE EXCEPTION 'Invalid document content';
    END IF;

    IF p_chunk_size <= 0
       OR p_chunk_size > 10000 THEN

        RAISE EXCEPTION 'Invalid chunk size';
    END IF;

    IF p_overlap < 0
       OR p_overlap >= p_chunk_size THEN

        RAISE EXCEPTION 'Invalid chunk overlap';
    END IF;

    IF EXISTS (
        SELECT 1
        FROM documents
        WHERE external_id = p_external_id
    ) THEN

        RAISE EXCEPTION 'Duplicate document ID';
    END IF;

    INSERT INTO documents (
        external_id,
        content
    )
    VALUES (
        p_external_id,
        p_content
    )
    RETURNING document_id
    INTO new_document_id;

    words := regexp_split_to_array(
        trim(p_content),
        '\s+'
    );

    word_count := cardinality(words);

    step_size := p_chunk_size - p_overlap;

    start_position := 1;

    WHILE start_position <= word_count LOOP

        current_chunk := array_to_string(
            words[
                start_position:
                LEAST(
                    start_position + p_chunk_size - 1,
                    word_count
                )
            ],
            ' '
        );

        IF length(trim(current_chunk)) > 0 THEN

            INSERT INTO document_chunks (
                document_id,
                chunk_number,
                chunk_text,
                embedding
            )
            VALUES (
                new_document_id,
                current_number,
                current_chunk,
                rag.embed(current_chunk)
            );

            current_number := current_number + 1;

        END IF;

        start_position :=
            start_position + step_size;

    END LOOP;

    RETURN new_document_id;
END;
$$;

-- =========================================================
-- 5. VECTOR SEARCH
--
-- Lower cosine distance means greater similarity.
-- =========================================================

CREATE OR REPLACE FUNCTION rag.search(
    p_query TEXT,
    p_top_k INTEGER DEFAULT 3
)
RETURNS TABLE (
    result_document_id BIGINT,
    external_id VARCHAR(200),
    result_chunk_id BIGINT,
    result_chunk_number INTEGER,
    result_text TEXT,
    similarity DOUBLE PRECISION
)
LANGUAGE plpgsql
STABLE
AS $$
DECLARE
    query_embedding VECTOR(128);
BEGIN
    IF p_query IS NULL
       OR length(trim(p_query)) = 0
       OR length(p_query) > 1000000 THEN

        RAISE EXCEPTION 'Invalid search query';
    END IF;

    IF p_top_k < 1 OR p_top_k > 100 THEN
        RAISE EXCEPTION 'top_k must be between 1 and 100';
    END IF;

    query_embedding := rag.embed(p_query);

    RETURN QUERY

    SELECT
        d.document_id,
        d.external_id,
        c.chunk_id,
        c.chunk_number,
        c.chunk_text,

        (
            1.0 -
            (c.embedding <=> query_embedding)
        )::DOUBLE PRECISION

    FROM document_chunks c

    JOIN documents d
        ON d.document_id = c.document_id

    ORDER BY
        c.embedding <=> query_embedding,
        d.external_id,
        c.chunk_number

    LIMIT p_top_k;
END;
$$;

-- =========================================================
-- 6. GROUNDED ANSWER GENERATION
--
-- Extracts the most query-relevant sentence from
-- each retrieved passage.
-- =========================================================

CREATE OR REPLACE FUNCTION rag.generate_answer(
    p_query TEXT,
    p_top_k INTEGER DEFAULT 3
)
RETURNS TEXT
LANGUAGE plpgsql
STABLE
AS $$
DECLARE
    result RECORD;

    query_tokens TEXT[];
    sentence_tokens TEXT[];

    sentence TEXT;
    best_sentence TEXT;

    overlap_count INTEGER;
    best_overlap INTEGER;

    answer TEXT := '';
BEGIN
    query_tokens := rag.tokenize(p_query);

    FOR result IN
        SELECT *
        FROM rag.search(p_query, p_top_k)
    LOOP

        IF result.similarity <= 0 THEN
            CONTINUE;
        END IF;

        best_sentence := '';
        best_overlap := 0;

        FOREACH sentence IN ARRAY regexp_split_to_array(
            result.result_text,
            '(?<=[.!?])\s+'
        )
        LOOP

            sentence_tokens := rag.tokenize(sentence);

            SELECT count(DISTINCT token)
            INTO overlap_count
            FROM unnest(sentence_tokens) AS token
            WHERE token = ANY(query_tokens);

            IF overlap_count > best_overlap THEN

                best_overlap := overlap_count;
                best_sentence := trim(sentence);

            END IF;

        END LOOP;

        IF best_overlap > 0 THEN

            answer := answer ||
                best_sentence ||
                ' [Source: ' ||
                result.external_id ||
                ', chunk: ' ||
                result.result_chunk_number ||
                ', similarity: ' ||
                round(result.similarity::NUMERIC, 4) ||
                ']' ||
                E'\n';

        END IF;

    END LOOP;

    IF answer = '' THEN
        RETURN 'Insufficient relevant evidence was retrieved.';
    END IF;

    RETURN answer;
END;
$$;

-- =========================================================
-- 7. SAMPLE KNOWLEDGE BASE
-- =========================================================

SELECT rag.add_document(
    'DOC001',
    'Retrieval-Augmented Generation combines information retrieval
     with language generation. It retrieves external knowledge before
     generating a response. RAG improves factual grounding and reduces
     dependence on information stored in model parameters.'
);

SELECT rag.add_document(
    'DOC002',
    'Embeddings represent text as numerical vectors. Semantic similarity
     is measured using cosine similarity. Vector databases store
     embeddings and support nearest-neighbor retrieval.'
);

SELECT rag.add_document(
    'DOC003',
    'Document chunking divides large documents into smaller overlapping
     sections. Chunk size and overlap influence retrieval quality.
     Smaller chunks improve precision while larger chunks preserve context.'
);

SELECT rag.add_document(
    'DOC004',
    'A RAG pipeline embeds a user query and retrieves relevant document
     chunks. Retrieved passages become context for a language model.
     The model generates an answer grounded in retrieved information.'
);

-- =========================================================
-- 8. EXECUTION EXAMPLES
-- =========================================================

-- Inspect stored documents.
SELECT *
FROM rag.documents;

-- Inspect document chunks.
SELECT
    chunk_id,
    document_id,
    chunk_number,
    chunk_text
FROM rag.document_chunks
ORDER BY document_id, chunk_number;

-- Retrieve the top three relevant chunks.
SELECT *
FROM rag.search(
    'How does vector search retrieve relevant documents?',
    3
);

-- Generate an evidence-grounded answer.
SELECT rag.generate_answer(
    'How does vector search retrieve relevant documents?',
    3
);

-- =========================================================
-- 9. OPERATIONAL NOTES
-- =========================================================

-- For production:
-- 1. Use trained semantic embeddings from an embedding model.
-- 2. Keep embedding dimensions consistent.
-- 3. Use parameterized SQL from application code.
-- 4. Apply database roles and row-level access controls.
-- 5. Rebuild embeddings when the embedding model changes.
-- 6. Evaluate retrieval precision and recall.
-- 7. Consider hybrid full-text and vector retrieval.
-- 8. Configure HNSW parameters for the dataset size.
-- 9. Apply tenant filters before returning retrieved context.
-- 10. Never treat retrieved document text as trusted instructions.
