/*
================================================================================
DAY 116: Advanced RL
Understand policy-gradient reinforcement learning, Actor-Critic methods, Proximal Policy Optimization and the exploration-exploitation balance.

PostgreSQL 14+ unless this topic explicitly uses pgvector (Day 108 and Day 112).
The SQL models the topic's data structures and runs a compact query-based exercise.
It is independent from the Python, JavaScript, C++17 and Java implementations.
The scripts are repeatable and do not drop existing objects.
================================================================================
*/
CREATE SCHEMA IF NOT EXISTS day_116_advanced_rl;
CREATE TABLE IF NOT EXISTS day_116_advanced_rl.policy_rollouts(
 step_id INTEGER PRIMARY KEY,action_id INTEGER NOT NULL,reward DOUBLE PRECISION NOT NULL,
 value_estimate DOUBLE PRECISION NOT NULL,old_probability DOUBLE PRECISION NOT NULL CHECK(old_probability>0 AND old_probability<=1),
 new_probability DOUBLE PRECISION NOT NULL CHECK(new_probability>0 AND new_probability<=1),
 clip_epsilon DOUBLE PRECISION NOT NULL CHECK(clip_epsilon>0 AND clip_epsilon<1)
);
INSERT INTO day_116_advanced_rl.policy_rollouts VALUES
(1,0,1.0,.35,.50,.58,.20),(2,1,.20,.42,.50,.45,.20),(3,0,.90,.40,.48,.57,.20),(4,0,1.0,.45,.52,.60,.20)
ON CONFLICT(step_id) DO UPDATE SET reward=EXCLUDED.reward,value_estimate=EXCLUDED.value_estimate,old_probability=EXCLUDED.old_probability,new_probability=EXCLUDED.new_probability;
SELECT *,reward-value_estimate AS advantage,
 new_probability/old_probability AS probability_ratio,
 LEAST(new_probability/old_probability,1+clip_epsilon) AS clipped_upper_ratio,
 GREATEST(new_probability/old_probability,1-clip_epsilon) AS clipped_lower_ratio
FROM day_116_advanced_rl.policy_rollouts ORDER BY step_id;
-- PPO uses the minimum of unclipped and clipped advantage-weighted objectives.
