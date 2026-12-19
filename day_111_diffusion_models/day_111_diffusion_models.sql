/*
================================================================================
DAY 111: Diffusion Models
Understand diffusion models by following the forward corruption process and reverse denoising process, including noise schedules and timestep conditioning.

PostgreSQL 14+ unless this topic explicitly uses pgvector (Day 108 and Day 112).
The SQL models the topic's data structures and runs a compact query-based exercise.
It is independent from the Python, JavaScript, C++17 and Java implementations.
The scripts are repeatable and do not drop existing objects.
================================================================================
*/
CREATE SCHEMA IF NOT EXISTS day_111_diffusion_models;
CREATE TABLE IF NOT EXISTS day_111_diffusion_models.noise_schedule(
 timestep INTEGER PRIMARY KEY,alpha DOUBLE PRECISION NOT NULL CHECK(alpha BETWEEN 0 AND 1),
 alpha_bar DOUBLE PRECISION NOT NULL CHECK(alpha_bar BETWEEN 0 AND 1),
 clean_signal DOUBLE PRECISION NOT NULL,noise_sample DOUBLE PRECISION NOT NULL,
 noisy_signal DOUBLE PRECISION,estimated_clean DOUBLE PRECISION,reverse_signal DOUBLE PRECISION
);
WITH schedule(t,alpha,alpha_bar) AS(VALUES (1,.90,.90),(2,.75,.675),(3,.60,.405)),
forward AS(SELECT *,sqrt(alpha_bar)*.75+sqrt(1-alpha_bar)*.35 xt FROM schedule),
reverse AS(SELECT *, (xt-sqrt(1-alpha_bar)*.30)/sqrt(alpha_bar) xhat FROM forward),
previous AS(SELECT *,CASE WHEN t=1 THEN 1.0 ELSE lag(alpha_bar,1,1.0) OVER(ORDER BY t) END previous_bar FROM reverse)
INSERT INTO day_111_diffusion_models.noise_schedule
SELECT t,alpha,alpha_bar,.75,.35,xt,xhat,sqrt(previous_bar)*xhat+sqrt(1-previous_bar)*.30 FROM previous
ON CONFLICT(timestep) DO UPDATE SET alpha=EXCLUDED.alpha,alpha_bar=EXCLUDED.alpha_bar,noisy_signal=EXCLUDED.noisy_signal,estimated_clean=EXCLUDED.estimated_clean,reverse_signal=EXCLUDED.reverse_signal;
SELECT * FROM day_111_diffusion_models.noise_schedule ORDER BY timestep;
-- A learned noise predictor replaces the known teaching value .30 during real sampling.
