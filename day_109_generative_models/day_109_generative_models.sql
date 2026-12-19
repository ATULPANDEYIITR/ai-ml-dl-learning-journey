/*
================================================================================
DAY 109: Generative Models
Understand how generative models learn data distributions, focusing on autoencoders, variational autoencoders, latent spaces and reconstruction loss.

PostgreSQL 14+ unless this topic explicitly uses pgvector (Day 108 and Day 112).
The SQL models the topic's data structures and runs a compact query-based exercise.
It is independent from the Python, JavaScript, C++17 and Java implementations.
The scripts are repeatable and do not drop existing objects.
================================================================================
*/
CREATE SCHEMA IF NOT EXISTS day_109_generative_models;
CREATE TABLE IF NOT EXISTS day_109_generative_models.vae_forward_pass(
 run_id TEXT PRIMARY KEY,input_value DOUBLE PRECISION NOT NULL CHECK(input_value BETWEEN 0 AND 1),
 mu DOUBLE PRECISION NOT NULL,log_variance DOUBLE PRECISION NOT NULL,
 epsilon DOUBLE PRECISION NOT NULL,reconstruction DOUBLE PRECISION,
 reconstruction_bce DOUBLE PRECISION,kl_divergence DOUBLE PRECISION,total_loss DOUBLE PRECISION
);
WITH params AS(SELECT 'sample-001'::text run_id,0.80::double precision x,0.50::double precision mu,-0.40::double precision log_var,0.25::double precision epsilon),
latent AS(SELECT *,mu+exp(0.5*log_var)*epsilon z FROM params),
decoded AS(SELECT *,1/(1+exp(-(1.2*z-0.1))) x_hat FROM latent),
losses AS(SELECT *,-(x*ln(x_hat)+(1-x)*ln(1-x_hat)) bce,
 -0.5*(1+log_var-mu*mu-exp(log_var)) kl FROM decoded)
INSERT INTO day_109_generative_models.vae_forward_pass(run_id,input_value,mu,log_variance,epsilon,reconstruction,reconstruction_bce,kl_divergence,total_loss)
SELECT run_id,x,mu,log_var,epsilon,x_hat,bce,kl,bce+kl FROM losses
ON CONFLICT(run_id) DO UPDATE SET reconstruction=EXCLUDED.reconstruction,reconstruction_bce=EXCLUDED.reconstruction_bce,kl_divergence=EXCLUDED.kl_divergence,total_loss=EXCLUDED.total_loss;
SELECT *,reconstruction_bce+kl_divergence AS elbo_loss FROM day_109_generative_models.vae_forward_pass;
-- Beta-VAE changes the weight on KL; training requires minibatch gradients and a decoder network.
