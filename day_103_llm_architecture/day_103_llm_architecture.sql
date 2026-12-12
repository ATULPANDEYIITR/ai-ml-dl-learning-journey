/*
 * LLM ARCHITECTURE SIMULATOR
 * PostgreSQL implementation of a miniature decoder-only Transformer.
 *
 * Implements:
 * 1. Tokenization
 * 2. Token and positional embeddings
 * 3. Causal self-attention
 * 4. Residual connections
 * 5. Layer normalization
 * 6. MLP with ReLU activation
 * 7. Output logits and next-token prediction
 *
 * Requirements: PostgreSQL 14+
 *
 * Run:
 *   psql -d your_database -f llm_architecture.sql
 */

BEGIN;

CREATE SCHEMA IF NOT EXISTS llm_simulator;

CREATE TABLE IF NOT EXISTS llm_simulator.vocabulary (
    token_id INTEGER PRIMARY KEY,
    token TEXT UNIQUE NOT NULL,
    CONSTRAINT valid_token_id CHECK (
        token_id >= 0 AND token_id < 8
    ),
    CONSTRAINT valid_token CHECK (
        token ~ '^[a-z]+$'
    )
);

INSERT INTO llm_simulator.vocabulary (token_id, token)
VALUES
    (0, 'the'),
    (1, 'model'),
    (2, 'learns'),
    (3, 'language'),
    (4, 'data'),
    (5, 'ai'),
    (6, 'transformer'),
    (7, 'token')
ON CONFLICT (token_id) DO UPDATE
SET token = EXCLUDED.token;

CREATE OR REPLACE FUNCTION llm_simulator.tokenize(
    p_text TEXT
)
RETURNS INTEGER[]
LANGUAGE plpgsql
STABLE
AS $$
DECLARE
    v_words TEXT[];
    v_tokens INTEGER[] := ARRAY[]::INTEGER[];
    v_word TEXT;
    v_id INTEGER;
BEGIN
    IF p_text IS NULL OR btrim(p_text) = '' THEN
        RAISE EXCEPTION 'Input text cannot be empty.';
    END IF;

    v_words := regexp_split_to_array(
        lower(btrim(p_text)),
        '\s+'
    );

    IF cardinality(v_words) > 32 THEN
        RAISE EXCEPTION 'Maximum sequence length exceeded.';
    END IF;

    FOREACH v_word IN ARRAY v_words LOOP
        SELECT token_id
        INTO v_id
        FROM llm_simulator.vocabulary
        WHERE token = v_word;

        IF NOT FOUND THEN
            RAISE EXCEPTION 'Unknown token: %', v_word;
        END IF;

        v_tokens := array_append(v_tokens, v_id);
    END LOOP;

    RETURN v_tokens;
END;
$$;


CREATE OR REPLACE FUNCTION llm_simulator.embedding(
    p_token_id INTEGER,
    p_position INTEGER
)
RETURNS DOUBLE PRECISION[]
LANGUAGE plpgsql
IMMUTABLE
AS $$
DECLARE
    v_result DOUBLE PRECISION[] := ARRAY[]::DOUBLE PRECISION[];
    d INTEGER;
    v_token DOUBLE PRECISION;
    v_position DOUBLE PRECISION;
BEGIN
    IF p_token_id < 0 OR p_token_id >= 8 THEN
        RAISE EXCEPTION 'Invalid token ID.';
    END IF;

    IF p_position < 0 OR p_position >= 32 THEN
        RAISE EXCEPTION 'Invalid position.';
    END IF;

    FOR d IN 0..3 LOOP
        v_token :=
            ((((p_token_id + 1) * (d + 2)) % 7) - 3) * 0.1;

        v_position :=
            ((((p_position + 2) * (d + 1)) % 5) - 2) * 0.05;

        v_result := array_append(
            v_result,
            v_token + v_position
        );
    END LOOP;

    RETURN v_result;
END;
$$;


CREATE OR REPLACE FUNCTION llm_simulator.dot_product(
    p_a DOUBLE PRECISION[],
    p_b DOUBLE PRECISION[]
)
RETURNS DOUBLE PRECISION
LANGUAGE plpgsql
IMMUTABLE
AS $$
DECLARE
    d INTEGER;
    v_result DOUBLE PRECISION := 0;
BEGIN
    IF cardinality(p_a) <> 4 OR cardinality(p_b) <> 4 THEN
        RAISE EXCEPTION 'Vectors must have dimension 4.';
    END IF;

    FOR d IN 1..4 LOOP
        v_result := v_result + p_a[d] * p_b[d];
    END LOOP;

    RETURN v_result;
END;
$$;


CREATE OR REPLACE FUNCTION llm_simulator.layer_norm(
    p_vector DOUBLE PRECISION[]
)
RETURNS DOUBLE PRECISION[]
LANGUAGE plpgsql
IMMUTABLE
AS $$
DECLARE
    v_mean DOUBLE PRECISION := 0;
    v_variance DOUBLE PRECISION := 0;
    v_scale DOUBLE PRECISION;
    v_result DOUBLE PRECISION[] := ARRAY[]::DOUBLE PRECISION[];
    d INTEGER;
BEGIN
    IF cardinality(p_vector) <> 4 THEN
        RAISE EXCEPTION 'Layer normalization requires dimension 4.';
    END IF;

    FOR d IN 1..4 LOOP
        v_mean := v_mean + p_vector[d];
    END LOOP;

    v_mean := v_mean / 4.0;

    FOR d IN 1..4 LOOP
        v_variance := v_variance +
            power(p_vector[d] - v_mean, 2);
    END LOOP;

    v_variance := v_variance / 4.0;

    v_scale := sqrt(v_variance + 0.00001);

    FOR d IN 1..4 LOOP
        v_result := array_append(
            v_result,
            (p_vector[d] - v_mean) / v_scale
        );
    END LOOP;

    RETURN v_result;
END;
$$;


CREATE OR REPLACE FUNCTION llm_simulator.softmax(
    p_scores DOUBLE PRECISION[]
)
RETURNS DOUBLE PRECISION[]
LANGUAGE plpgsql
IMMUTABLE
AS $$
DECLARE
    v_max DOUBLE PRECISION;
    v_total DOUBLE PRECISION := 0;
    v_result DOUBLE PRECISION[] := ARRAY[]::DOUBLE PRECISION[];
    v_value DOUBLE PRECISION;
BEGIN
    IF cardinality(p_scores) = 0 THEN
        RAISE EXCEPTION 'Softmax input cannot be empty.';
    END IF;

    SELECT max(value)
    INTO v_max
    FROM unnest(p_scores) AS scores(value);

    FOREACH v_value IN ARRAY p_scores LOOP
        v_value := exp(v_value - v_max);
        v_result := array_append(v_result, v_value);
        v_total := v_total + v_value;
    END LOOP;

    IF v_total <= 0 OR v_total = 'Infinity'::DOUBLE PRECISION
       OR v_total = 'NaN'::DOUBLE PRECISION THEN
        RAISE EXCEPTION 'Invalid softmax normalization.';
    END IF;

    FOR i IN 1..cardinality(v_result) LOOP
        v_result[i] := v_result[i] / v_total;
    END LOOP;

    RETURN v_result;
END;
$$;


CREATE OR REPLACE FUNCTION llm_simulator.mlp(
    p_vector DOUBLE PRECISION[]
)
RETURNS DOUBLE PRECISION[]
LANGUAGE plpgsql
IMMUTABLE
AS $$
DECLARE
    v_hidden DOUBLE PRECISION[] := ARRAY[0, 0, 0, 0]::DOUBLE PRECISION[];
    v_output DOUBLE PRECISION[] := ARRAY[0, 0, 0, 0]::DOUBLE PRECISION[];
    d INTEGER;
    h INTEGER;
    v_weight DOUBLE PRECISION;
BEGIN
    IF cardinality(p_vector) <> 4 THEN
        RAISE EXCEPTION 'MLP requires dimension 4.';
    END IF;

    -- First linear layer with ReLU.
    FOR h IN 0..3 LOOP
        FOR d IN 0..3 LOOP
            v_weight :=
                ((((d + 1) * (h + 2)) % 5) - 2) * 0.1;

            v_hidden[h + 1] :=
                v_hidden[h + 1] +
                p_vector[d + 1] * v_weight;
        END LOOP;

        v_hidden[h + 1] := greatest(0, v_hidden[h + 1]);
    END LOOP;

    -- Second linear layer.
    FOR d IN 0..3 LOOP
        FOR h IN 0..3 LOOP
            v_weight :=
                ((((h + 2) * (d + 1)) % 5) - 2) * 0.1;

            v_output[d + 1] :=
                v_output[d + 1] +
                v_hidden[h + 1] * v_weight;
        END LOOP;
    END LOOP;

    RETURN v_output;
END;
$$;


CREATE OR REPLACE FUNCTION llm_simulator.forward(
    p_text TEXT
)
RETURNS TABLE (
    token_ids INTEGER[],
    output_logits DOUBLE PRECISION[],
    predicted_token TEXT
)
LANGUAGE plpgsql
STABLE
AS $$
DECLARE
    v_tokens INTEGER[];
    v_embeddings DOUBLE PRECISION[][] := ARRAY[]::DOUBLE PRECISION[][];
    v_attention DOUBLE PRECISION[][] := ARRAY[]::DOUBLE PRECISION[][];
    v_normalized DOUBLE PRECISION[][] := ARRAY[]::DOUBLE PRECISION[][];
    v_encoded DOUBLE PRECISION[][] := ARRAY[]::DOUBLE PRECISION[][];
    v_scores DOUBLE PRECISION[];
    v_weights DOUBLE PRECISION[];
    v_context DOUBLE PRECISION[];
    v_residual DOUBLE PRECISION[];
    v_feedforward DOUBLE PRECISION[];
    v_logits DOUBLE PRECISION[] := ARRAY[]::DOUBLE PRECISION[];
    v_prediction_id INTEGER;
    v_best DOUBLE PRECISION;
    v_current DOUBLE PRECISION;
    v_i INTEGER;
    v_j INTEGER;
    v_d INTEGER;
    v_n INTEGER;
BEGIN
    v_tokens := llm_simulator.tokenize(p_text);
    v_n := cardinality(v_tokens);

    -- Generate token and positional embeddings.
    FOR v_i IN 1..v_n LOOP
        v_embeddings := array_append(
            v_embeddings,
            llm_simulator.embedding(
                v_tokens[v_i],
                v_i - 1
            )
        );
    END LOOP;

    -- Causal self-attention.
    FOR v_i IN 1..v_n LOOP
        v_scores := ARRAY[]::DOUBLE PRECISION[];

        -- Only current and previous positions are accessible.
        FOR v_j IN 1..v_i LOOP
            v_scores := array_append(
                v_scores,
                llm_simulator.dot_product(
                    v_embeddings[v_i],
                    v_embeddings[v_j]
                ) / sqrt(4.0)
            );
        END LOOP;

        v_weights := llm_simulator.softmax(v_scores);

        v_context := ARRAY[0, 0, 0, 0]::DOUBLE PRECISION[];

        FOR v_j IN 1..v_i LOOP
            FOR v_d IN 1..4 LOOP
                v_context[v_d] := v_context[v_d] +
                    v_weights[v_j] * v_embeddings[v_j][v_d];
            END LOOP;
        END LOOP;

        v_attention := array_append(v_attention, v_context);
    END LOOP;

    -- Attention residual and layer normalization.
    FOR v_i IN 1..v_n LOOP
        v_residual := ARRAY[]::DOUBLE PRECISION[];

        FOR v_d IN 1..4 LOOP
            v_residual := array_append(
                v_residual,
                v_embeddings[v_i][v_d] +
                v_attention[v_i][v_d]
            );
        END LOOP;

        v_normalized := array_append(
            v_normalized,
            llm_simulator.layer_norm(v_residual)
        );
    END LOOP;

    -- MLP residual and second layer normalization.
    FOR v_i IN 1..v_n LOOP
        v_feedforward := llm_simulator.mlp(v_normalized[v_i]);
        v_residual := ARRAY[]::DOUBLE PRECISION[];

        FOR v_d IN 1..4 LOOP
            v_residual := array_append(
                v_residual,
                v_normalized[v_i][v_d] +
                v_feedforward[v_d]
            );
        END LOOP;

        v_encoded := array_append(
            v_encoded,
            llm_simulator.layer_norm(v_residual)
        );
    END LOOP;

    -- Output projection using token embeddings.
    FOR v_i IN 0..7 LOOP
        v_current := llm_simulator.dot_product(
            v_encoded[v_n],
            llm_simulator.embedding(v_i, 0)
        );

        v_logits := array_append(v_logits, v_current);
    END LOOP;

    -- Greedy next-token selection.
    v_prediction_id := 0;
    v_best := v_logits[1];

    FOR v_i IN 2..8 LOOP
        IF v_logits[v_i] > v_best THEN
            v_best := v_logits[v_i];
            v_prediction_id := v_i - 1;
        END IF;
    END LOOP;

    RETURN QUERY
    SELECT
        v_tokens,
        v_logits,
        vocabulary.token
    FROM llm_simulator.vocabulary AS vocabulary
    WHERE vocabulary.token_id = v_prediction_id;
END;
$$;

COMMIT;

-- Execute the complete Transformer forward pass.
SELECT *
FROM llm_simulator.forward('the model learns language');

-- Additional valid test:
-- SELECT * FROM llm_simulator.forward('ai transformer token');

-- Invalid token example:
-- SELECT * FROM llm_simulator.forward('unknown word');
