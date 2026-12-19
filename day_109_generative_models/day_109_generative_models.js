"use strict";
/**
 * Day 109: Generative Models
 * Understand how generative models learn data distributions, focusing on autoencoders, variational autoencoders, latent spaces and reconstruction loss.
 *
 * Deterministic, dependency-free algorithmic learning lab.
 * Requires Node.js 18+. No cloud credentials or external services are used.
 */

function sigmoid(x) {
    // Stable logistic function avoids overflow for large negative inputs.
    if (x >= 0) { const z = Math.exp(-x); return 1 / (1 + z); }
    const z = Math.exp(x); return z / (1 + z);
}
function normalize(vector) {
    const norm = Math.sqrt(vector.reduce((sum,x)=>sum+x*x,0));
    return norm ? vector.map(x=>x/norm) : vector.map(()=>0);
}
function cosine(a,b) {
    if (a.length !== b.length) throw new Error("Vector dimensions must match.");
    const denominator = Math.sqrt(a.reduce((s,x)=>s+x*x,0) * b.reduce((s,x)=>s+x*x,0));
    return denominator ? a.reduce((s,x,i)=>s+x*b[i],0)/denominator : 0;
}
function softmax(logits) {
    if (!logits.length) throw new Error("Softmax needs at least one logit.");
    const maximum=Math.max(...logits), exponents=logits.map(x=>Math.exp(x-maximum));
    const total=exponents.reduce((s,x)=>s+x,0);
    return exponents.map(x=>x/total);
}
function runDemo() {
    const x=0.80, mu=0.50, logVariance=-0.40, epsilon=0.25;
    const std=Math.exp(0.5*logVariance), z=mu+std*epsilon;
    const xHat=sigmoid(1.2*z-0.1);
    const bce=-(x*Math.log(xHat)+(1-x)*Math.log(1-xHat));
    const kl=-0.5*(1+logVariance-mu*mu-Math.exp(logVariance));
    console.log({input:x,mu,logVariance,epsilon,latent:z,reconstruction:xHat,bce,kl,vaeLoss:bce+kl});
    console.log("The epsilon sample is independent noise; gradients flow through the encoder parameters.");
}
function main() {
    try {
        console.log("AI / ML / DL LEARNING LAB | DAY 109: Generative Models");
        console.log("=".repeat(78));
        runDemo();
        if (process.argv.includes("--json")) {
            console.log(JSON.stringify({day:109,topic:"Generative Models",status:"completed",note:"Sample demonstration completed."},null,2));
        }
    } catch (error) {
        console.error("Input or calculation error:",error.message);
        process.exitCode=2;
    }
}
if (require.main === module) main();
module.exports = {runDemo, sigmoid, normalize, cosine, softmax};
