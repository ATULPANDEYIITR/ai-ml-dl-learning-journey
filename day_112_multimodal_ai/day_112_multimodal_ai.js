"use strict";
/**
 * Day 112: Multimodal AI
 * Understand systems that learn from and connect multiple data modalities, especially vision-language representations, image-text alignment and multimodal embeddings.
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
    const text=normalize([0.80,0.10,0.20,0]), image=normalize([0.75,0.15,0.25,0.05]);
    const unrelated=normalize([0,0.10,0.90,0.20]), temperature=0.10;
    const positive=cosine(text,image), negative=cosine(text,unrelated);
    const contrastiveLoss=Math.log1p(Math.exp(-(positive-negative)/temperature));
    const fused=normalize(text.map((v,i)=>0.5*(v+image[i])));
    console.log({matchedSimilarity:positive,unmatchedSimilarity:negative,contrastiveLoss,fused:fused.map(x=>Number(x.toFixed(4)))});
    console.log("Shared embedding spaces enable text-to-image and image-to-text retrieval.");
}
function main() {
    try {
        console.log("AI / ML / DL LEARNING LAB | DAY 112: Multimodal AI");
        console.log("=".repeat(78));
        runDemo();
        if (process.argv.includes("--json")) {
            console.log(JSON.stringify({day:112,topic:"Multimodal AI",status:"completed",note:"Sample demonstration completed."},null,2));
        }
    } catch (error) {
        console.error("Input or calculation error:",error.message);
        process.exitCode=2;
    }
}
if (require.main === module) main();
module.exports = {runDemo, sigmoid, normalize, cosine, softmax};
