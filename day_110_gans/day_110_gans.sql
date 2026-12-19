/*
================================================================================
DAY 110: GANs
Understand generative adversarial networks through the generator-discriminator game, adversarial objectives, training alternation and mode-collapse diagnostics.

PostgreSQL 14+ unless this topic explicitly uses pgvector (Day 108 and Day 112).
The SQL models the topic's data structures and runs a compact query-based exercise.
It is independent from the Python, JavaScript, C++17 and Java implementations.
The scripts are repeatable and do not drop existing objects.
================================================================================
*/
CREATE SCHEMA IF NOT EXISTS day_110_gans;
CREATE TABLE IF NOT EXISTS day_110_gans.training_steps(
 step_no INTEGER PRIMARY KEY, generator_scale DOUBLE PRECISION NOT NULL,
 discriminator_weight DOUBLE PRECISION NOT NULL, discriminator_bias DOUBLE PRECISION NOT NULL,
 discriminator_loss DOUBLE PRECISION NOT NULL, generator_loss DOUBLE PRECISION NOT NULL,
 diversity_proxy DOUBLE PRECISION NOT NULL
);
INSERT INTO day_110_gans.training_steps VALUES
(1,0.251,0.394,0.002,1.38,0.69,0.42),(2,0.254,0.389,0.004,1.35,0.68,0.44),
(3,0.258,0.383,0.006,1.32,0.67,0.46),(4,0.263,0.377,0.008,1.29,0.66,0.48),
(5,0.269,0.370,0.010,1.26,0.65,0.50),(6,0.276,0.362,0.012,1.23,0.64,0.51)
ON CONFLICT(step_no) DO UPDATE SET generator_scale=EXCLUDED.generator_scale,discriminator_weight=EXCLUDED.discriminator_weight,discriminator_bias=EXCLUDED.discriminator_bias,discriminator_loss=EXCLUDED.discriminator_loss,generator_loss=EXCLUDED.generator_loss,diversity_proxy=EXCLUDED.diversity_proxy;
SELECT *,CASE WHEN diversity_proxy<0.2 THEN 'POSSIBLE_MODE_COLLAPSE' ELSE 'DIVERSITY_CHECK_REQUIRED' END diversity_status
FROM day_110_gans.training_steps ORDER BY step_no;
-- These records illustrate alternating updates; the Python/JS/C++/Java scripts calculate gradients.
