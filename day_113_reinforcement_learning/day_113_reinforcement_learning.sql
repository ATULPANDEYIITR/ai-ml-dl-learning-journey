/*
================================================================================
DAY 113: Reinforcement Learning
Understand the reinforcement-learning loop involving agents, environments, states, actions, rewards and policies, and implement a small tabular Q-learning agent.

PostgreSQL 14+ unless this topic explicitly uses pgvector (Day 108 and Day 112).
The SQL models the topic's data structures and runs a compact query-based exercise.
It is independent from the Python, JavaScript, C++17 and Java implementations.
The scripts are repeatable and do not drop existing objects.
================================================================================
*/
CREATE SCHEMA IF NOT EXISTS day_113_reinforcement_learning;
CREATE TABLE IF NOT EXISTS day_113_reinforcement_learning.q_values(
 state_id INTEGER NOT NULL,action TEXT NOT NULL CHECK(action IN ('LEFT','RIGHT')),
 q_value DOUBLE PRECISION NOT NULL DEFAULT 0,visits INTEGER NOT NULL DEFAULT 0,
 PRIMARY KEY(state_id,action)
);
INSERT INTO day_113_reinforcement_learning.q_values(state_id,action) SELECT s,a FROM generate_series(0,4) s CROSS JOIN (VALUES('LEFT'),('RIGHT')) v(a)
ON CONFLICT DO NOTHING;
-- Illustrative learned policy snapshot after replaying a fixed training schedule.
UPDATE day_113_reinforcement_learning.q_values SET q_value=CASE (state_id,action)
 WHEN (0,'LEFT') THEN -0.08 WHEN (0,'RIGHT') THEN 0.72
 WHEN (1,'LEFT') THEN 0.30 WHEN (1,'RIGHT') THEN 0.86
 WHEN (2,'LEFT') THEN 0.48 WHEN (2,'RIGHT') THEN 0.98
 WHEN (3,'LEFT') THEN 0.55 WHEN (3,'RIGHT') THEN 1.00
 ELSE 0 END,
 visits=CASE WHEN state_id=4 THEN 0 ELSE 20+state_id*4 END;
SELECT state_id,action,q_value,visits,
 row_number() OVER(PARTITION BY state_id ORDER BY q_value DESC) AS policy_rank
FROM day_113_reinforcement_learning.q_values ORDER BY state_id,policy_rank;
-- This SQL table records policy estimates; Python/JS examples perform tabular Q-learning updates.
