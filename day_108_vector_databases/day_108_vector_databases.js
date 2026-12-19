"use strict";
/**
 * Day 108: Vector Databases
 * Understand vector databases as storage and retrieval systems for dense embeddings, including similarity measures, approximate-nearest-neighbour indexes and metadata filters.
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
    const documents = [
      { id:"doc-01", text:"vector search retrieves semantic neighbours", category:"engineering", embedding:[0.90,0.10,0,0] },
      { id:"doc-02", text:"image encoders map pixels to vectors", category:"vision", embedding:[0.10,0.90,0,0] },
      { id:"doc-03", text:"nearest neighbour search ranks embeddings", category:"engineering", embedding:[0.82,0.18,0.05,0] },
      { id:"doc-04", text:"reinforcement learning optimizes policies", category:"research", embedding:[0,0.05,0.95,0] }
    ];
    const query=[0.88,0.12,0.02,0], filter="engineering";
    const ranked=documents.filter(x=>x.category===filter)
      .map(x=>({...x,score:cosine(query,x.embedding)}))
      .sort((a,b)=>b.score-a.score || a.id.localeCompare(b.id));
    console.log("Filtered vector results:");
    ranked.slice(0,2).forEach((x,i)=>console.log(i+1,x.id,x.score.toFixed(4),x.text));
    console.log("Exact search is O(N*d); ANN indexes trade some recall for lower latency.");
}
function main() {
    try {
        console.log("AI / ML / DL LEARNING LAB | DAY 108: Vector Databases");
        console.log("=".repeat(78));
        runDemo();
        if (process.argv.includes("--json")) {
            console.log(JSON.stringify({day:108,topic:"Vector Databases",status:"completed",note:"Sample demonstration completed."},null,2));
        }
    } catch (error) {
        console.error("Input or calculation error:",error.message);
        process.exitCode=2;
    }
}
if (require.main === module) main();
module.exports = {runDemo, sigmoid, normalize, cosine, softmax};
