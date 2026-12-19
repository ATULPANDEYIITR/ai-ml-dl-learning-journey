"use strict";
/**
 * Day 118: Production AI
 * Understand how AI models are exposed through APIs and production serving systems, and how monitoring covers drift, latency, errors and scalability.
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
    const model={version:"classifier-2.1",weight:1.7,bias:-0.2};
    const requests=[{id:"r1",x:0.2,latency:34,label:0,drift:0.10},{id:"r2",x:0.8,latency:41,label:1,drift:0.18},{id:"r3",x:1.4,latency:125,label:1,drift:0.72},{id:"r4",x:0.6,latency:51,label:1,drift:0.22}];
    const rows=requests.map(r=>({...r,probability:sigmoid(model.weight*r.x+model.bias)})).map(r=>({...r,prediction:Number(r.probability>=0.5),error:Number(r.probability>=0.5)!==r.label}));
    const sorted=rows.map(r=>r.latency).sort((a,b)=>a-b),p95=sorted[Math.min(sorted.length-1,Math.ceil(0.95*sorted.length)-1)];
    const errorRate=rows.filter(r=>r.error).length/rows.length,meanDrift=rows.reduce((s,r)=>s+r.drift,0)/rows.length;
    console.log({model:model.version,requests:rows.length,p95LatencyMs:p95,errorRate,meanDrift});
    rows.forEach(r=>console.log(r.id,"prediction=",r.prediction,"probability=",r.probability.toFixed(3),"latency=",r.latency));
    console.log("Serving status:",p95>100||meanDrift>0.5?"ATTENTION":"HEALTHY");
    console.log("Monitor percentiles and compare drift with labelled outcomes; drift alone does not prove quality loss.");
}
function main() {
    try {
        console.log("AI / ML / DL LEARNING LAB | DAY 118: Production AI");
        console.log("=".repeat(78));
        runDemo();
        if (process.argv.includes("--json")) {
            console.log(JSON.stringify({day:118,topic:"Production AI",status:"completed",note:"Sample demonstration completed."},null,2));
        }
    } catch (error) {
        console.error("Input or calculation error:",error.message);
        process.exitCode=2;
    }
}
if (require.main === module) main();
module.exports = {runDemo, sigmoid, normalize, cosine, softmax};
