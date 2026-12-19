"use strict";
/**
 * Day 120: Capstone + Research Roadmap
 * Build an end-to-end AI system covering data preparation, training, evaluation, deployment, monitoring and a structured research specialization roadmap.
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
    const data=[[0,-0.1],[1,0.1],[2,0],[3,-0.1],[4,0.1],[5,0],[6,0.1],[7,-0.1],[8,0],[9,0.1]].map(([x,n])=>[x,2*x+1+n]);
    const train=data.slice(0,6),validation=data.slice(6,8),test=data.slice(8);
    let w=0,b=0;const lr=0.01;
    for(let epoch=0;epoch<2000;epoch++){
     const gw=train.reduce((s,[x,y])=>s+2*(w*x+b-y)*x/train.length,0);
     const gb=train.reduce((s,[x,y])=>s+2*(w*x+b-y)/train.length,0);
     w-=lr*gw;b-=lr*gb;
    }
    const rmse=rows=>Math.sqrt(rows.reduce((s,[x,y])=>s+(w*x+b-y)**2,0)/rows.length);
    const metrics={train:rmse(train),validation:rmse(validation),test:rmse(test)};
    const approved=metrics.validation<0.20&&metrics.test<0.20;
    console.log({model:`y=${w.toFixed(4)}x+${b.toFixed(4)}`,epochs:2000,metrics,deployment:approved?"APPROVED":"REJECTED"});
    console.log("Research roadmap: formulate a question; read primary papers; reproduce a baseline; report uncertainty; benchmark compute and quality; publish code and limitations.");
}
function main() {
    try {
        console.log("AI / ML / DL LEARNING LAB | DAY 120: Capstone + Research Roadmap");
        console.log("=".repeat(78));
        runDemo();
        if (process.argv.includes("--json")) {
            console.log(JSON.stringify({day:120,topic:"Capstone + Research Roadmap",status:"completed",note:"Sample demonstration completed."},null,2));
        }
    } catch (error) {
        console.error("Input or calculation error:",error.message);
        process.exitCode=2;
    }
}
if (require.main === module) main();
module.exports = {runDemo, sigmoid, normalize, cosine, softmax};
