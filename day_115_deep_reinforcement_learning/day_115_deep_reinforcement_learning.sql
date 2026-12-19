/*
================================================================================
DAY 115: Deep Reinforcement Learning
Understand deep reinforcement learning with Q-learning, Deep Q-Networks, replay buffers and target networks.

PostgreSQL 14+ unless this topic explicitly uses pgvector (Day 108 and Day 112).
The SQL models the topic's data structures and runs a compact query-based exercise.
It is independent from the Python, JavaScript, C++17 and Java implementations.
The scripts are repeatable and do not drop existing objects.
================================================================================
*/
CREATE SCHEMA IF NOT EXISTS day_115_deep_reinforcement_learning;
CREATE TABLE IF NOT EXISTS day_115_deep_reinforcement_learning.replay_buffer(
 transition_id INTEGER PRIMARY KEY,state_id INTEGER NOT NULL,action TEXT NOT NULL,
 reward DOUBLE PRECISION NOT NULL,next_state INTEGER NOT NULL,terminal BOOLEAN NOT NULL,
 insertion_step INTEGER NOT NULL
);
INSERT INTO day_115_deep_reinforcement_learning.replay_buffer VALUES
(1,0,'RIGHT',0,1,false,1),(2,1,'RIGHT',0,2,false,2),(3,2,'RIGHT',1,3,true,3),
(4,2,'LEFT',-.1,1,false,4),(5,1,'LEFT',-.1,0,false,5)
ON CONFLICT(transition_id) DO UPDATE SET reward=EXCLUDED.reward,next_state=EXCLUDED.next_state,terminal=EXCLUDED.terminal;
CREATE TABLE IF NOT EXISTS day_115_deep_reinforcement_learning.target_calculations(
 transition_id INTEGER PRIMARY KEY REFERENCES day_115_deep_reinforcement_learning.replay_buffer,
 online_prediction DOUBLE PRECISION NOT NULL,target_value DOUBLE PRECISION NOT NULL,
 td_error DOUBLE PRECISION NOT NULL,target_network_version INTEGER NOT NULL
);
INSERT INTO day_115_deep_reinforcement_learning.target_calculations VALUES
(1,.10,.95*.20,.95*.20-.10,1),(2,.12,.95*.30,.95*.30-.12,1),
(3,.20,1.00,.80,1),(4,.10,-.10,-.20,1),(5,.08,-.10,-.18,1)
ON CONFLICT(transition_id) DO UPDATE SET online_prediction=EXCLUDED.online_prediction,target_value=EXCLUDED.target_value,td_error=EXCLUDED.td_error,target_network_version=EXCLUDED.target_network_version;
SELECT r.*,t.online_prediction,t.target_value,t.td_error,t.target_network_version
FROM day_115_deep_reinforcement_learning.replay_buffer r JOIN day_115_deep_reinforcement_learning.target_calculations t USING(transition_id) ORDER BY insertion_step;
-- The full neural network and optimizer are represented by saved TD targets in this SQL view.
