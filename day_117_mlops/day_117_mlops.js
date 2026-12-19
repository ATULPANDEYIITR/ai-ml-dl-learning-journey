"use strict";
/**
 * Day 117: MLOps
 * Understand operational practices for model versioning, experiment tracking, reproducibility, model registries and controlled deployment.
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
    const runs=[
     {id:"run-001",dataset:"dataset-v3",code:"git:7a12c9e",seed:11,accuracy:0.91,latency:42,artifact:"sha256:abc001"},
     {id:"run-002",dataset:"dataset-v3",code:"git:7a12c9e",seed:11,accuracy:0.94,latency:48,artifact:"sha256:abc002"},
     {id:"run-003",dataset:"dataset-v2",code:"git:1f90a2d",seed:19,accuracy:0.96,latency:91,artifact:"sha256:abc003"}
    ];
    const eligible=runs.filter(r=>r.dataset&&r.code&&r.seed!==undefined&&r.artifact&&r.accuracy>=0.93&&r.latency<=70);
    eligible.sort((a,b)=>b.accuracy-a.accuracy||a.latency-b.latency);
    const registry={name:"support-ticket-classifier",versions:eligible.slice(0,1).map((r,i)=>({version:i+1,runId:r.id,artifact:r.artifact,stage:"Production"}))};
    runs.forEach(r=>console.log(r.id,"eligible=",eligible.includes(r),"accuracy=",r.accuracy,"latency=",r.latency));
    console.log("Registry:",registry);
    console.log("Run lineage binds data, source revision, seed, metrics and artifact checksum.");
}
function main() {
    try {
        console.log("AI / ML / DL LEARNING LAB | DAY 117: MLOps");
        console.log("=".repeat(78));
        runDemo();
        if (process.argv.includes("--json")) {
            console.log(JSON.stringify({day:117,topic:"MLOps",status:"completed",note:"Sample demonstration completed."},null,2));
        }
    } catch (error) {
        console.error("Input or calculation error:",error.message);
        process.exitCode=2;
    }
}
if (require.main === module) main();
module.exports = {runDemo, sigmoid, normalize, cosine, softmax};
