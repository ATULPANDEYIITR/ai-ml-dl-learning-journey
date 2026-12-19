/*
================================================================================
DAY 114: RL Fundamentals
Understand Markov decision processes, transition probabilities, rewards, value functions, policies and Bellman equations.

PostgreSQL 14+ unless this topic explicitly uses pgvector (Day 108 and Day 112).
The SQL models the topic's data structures and runs a compact query-based exercise.
It is independent from the Python, JavaScript, C++17 and Java implementations.
The scripts are repeatable and do not drop existing objects.
================================================================================
*/
CREATE SCHEMA IF NOT EXISTS day_114_rl_fundamentals;
CREATE TABLE IF NOT EXISTS day_114_rl_fundamentals.transitions(
 state_id INTEGER NOT NULL,action TEXT NOT NULL,next_state INTEGER NOT NULL,
 probability DOUBLE PRECISION NOT NULL CHECK(probability BETWEEN 0 AND 1),
 reward DOUBLE PRECISION NOT NULL,PRIMARY KEY(state_id,action,next_state)
);
INSERT INTO day_114_rl_fundamentals.transitions VALUES
(0,'safe',1,1.0,.20),(0,'fast',2,1.0,1.0),(1,'advance',2,1.0,.80),(1,'wait',1,1.0,.10)
ON CONFLICT(state_id,action,next_state) DO UPDATE SET probability=EXCLUDED.probability,reward=EXCLUDED.reward;
CREATE TABLE IF NOT EXISTS day_114_rl_fundamentals.state_values(state_id INTEGER PRIMARY KEY,value DOUBLE PRECISION NOT NULL);
INSERT INTO day_114_rl_fundamentals.state_values VALUES(0,0),(1,0),(2,0) ON CONFLICT DO NOTHING;
DO $$
DECLARE iteration INTEGER; delta DOUBLE PRECISION; gamma DOUBLE PRECISION:=0.90;
BEGIN
 FOR iteration IN 1..50 LOOP
  CREATE TEMP TABLE next_values AS
  SELECT sv.state_id,CASE WHEN sv.state_id=2 THEN 0 ELSE
   COALESCE((SELECT MAX(action_value) FROM (
    SELECT tr.action,SUM(tr.probability*(tr.reward+gamma*sv2.value)) action_value
    FROM day_114_rl_fundamentals.transitions tr JOIN day_114_rl_fundamentals.state_values sv2 ON sv2.state_id=tr.next_state
    WHERE tr.state_id=sv.state_id GROUP BY tr.action) a),0) END value
  FROM day_114_rl_fundamentals.state_values sv;
  SELECT MAX(ABS(n.value-s.value)) INTO delta FROM next_values n JOIN day_114_rl_fundamentals.state_values s USING(state_id);
  UPDATE day_114_rl_fundamentals.state_values s SET value=n.value FROM next_values n WHERE n.state_id=s.state_id;
  DROP TABLE next_values;
  EXIT WHEN delta<1e-10;
 END LOOP;
END $$;
SELECT * FROM day_114_rl_fundamentals.state_values ORDER BY state_id;
-- Bellman value iteration maximizes expected reward plus discounted next-state value.
