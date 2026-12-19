"use strict";
/**
 * Day 111: Diffusion Models
 * Understand diffusion models by following the forward corruption process and reverse denoising process, including noise schedules and timestep conditioning.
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
    const x0=0.75, predictedNoise=0.30;
    const schedule=[{t:1,alpha:0.90,bar:0.90},{t:2,alpha:0.75,bar:0.675},{t:3,alpha:0.60,bar:0.405}];
    for(let i=0;i<schedule.length;i++){
     const {t,alpha,bar}=schedule[i], noise=0.35;
     const xt=Math.sqrt(bar)*x0+Math.sqrt(1-bar)*noise;
     const x0hat=(xt-Math.sqrt(1-bar)*predictedNoise)/Math.sqrt(bar);
     const previous=i===0?1:schedule[i-1].bar;
     const xprev=Math.sqrt(previous)*x0hat+Math.sqrt(1-previous)*predictedNoise;
     console.log({t,alpha,alphaBar:bar,noisy:xt,estimatedClean:x0hat,reverseStep:xprev});
    }
    console.log("The denoiser estimates noise conditioned on timestep; the schedule controls signal-to-noise.");
}
function main() {
    try {
        console.log("AI / ML / DL LEARNING LAB | DAY 111: Diffusion Models");
        console.log("=".repeat(78));
        runDemo();
        if (process.argv.includes("--json")) {
            console.log(JSON.stringify({day:111,topic:"Diffusion Models",status:"completed",note:"Sample demonstration completed."},null,2));
        }
    } catch (error) {
        console.error("Input or calculation error:",error.message);
        process.exitCode=2;
    }
}
if (require.main === module) main();
module.exports = {runDemo, sigmoid, normalize, cosine, softmax};
