"use strict";
/**
 * Day 116: Advanced RL
 * Understand policy-gradient reinforcement learning, Actor-Critic methods, Proximal Policy Optimization and the exploration-exploitation balance.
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
    let logits=[0,0],critic=0.35;
    const actorLR=0.15,criticLR=0.10,clip=0.20,rollout=[[0,1.0],[1,0.2],[0,0.9],[0,1.0]];
    for(let step=0;step<rollout.length;step++){
     const [action,reward]=rollout[step],old=softmax(logits),oldP=old[action],advantage=reward-critic;
     for(let i=0;i<2;i++)logits[i]+=actorLR*advantage*((i===action?1:0)-old[i]);
     critic+=criticLR*advantage;
     const newP=softmax(logits)[action],ratio=newP/oldP,clipped=Math.max(1-clip,Math.min(1+clip,ratio));
     const objective=Math.min(ratio*advantage,clipped*advantage);
     console.log({step:step+1,reward,advantage,ratio,clippedObjective:objective,policy:softmax(logits)});
    }
    console.log("The critic estimates value; PPO clipping limits the incentive for large policy changes.");
}
function main() {
    try {
        console.log("AI / ML / DL LEARNING LAB | DAY 116: Advanced RL");
        console.log("=".repeat(78));
        runDemo();
        if (process.argv.includes("--json")) {
            console.log(JSON.stringify({day:116,topic:"Advanced RL",status:"completed",note:"Sample demonstration completed."},null,2));
        }
    } catch (error) {
        console.error("Input or calculation error:",error.message);
        process.exitCode=2;
    }
}
if (require.main === module) main();
module.exports = {runDemo, sigmoid, normalize, cosine, softmax};
