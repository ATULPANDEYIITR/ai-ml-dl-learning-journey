"use strict";
/**
 * Day 114: RL Fundamentals
 * Understand Markov decision processes, transition probabilities, rewards, value functions, policies and Bellman equations.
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
    const gamma=0.90, terminal=2;
    const mdp={0:{safe:[[1,1,0.20]],fast:[[1,2,1.00]]},1:{advance:[[1,2,0.80]],wait:[[1,1,0.10]]},2:{}};
    let values={0:0,1:0,2:0},delta=0,iteration=0;
    for(iteration=1;iteration<=50;iteration++){
     const next={...values};
     for(const [state,actions] of Object.entries(mdp)){
      if(Number(state)===terminal)continue;
      next[state]=Math.max(...Object.values(actions).map(outcomes=>outcomes.reduce((sum,[p,ns,r])=>sum+p*(r+gamma*values[ns]),0)));
     }
     delta=Math.max(...Object.keys(values).map(s=>Math.abs(next[s]-values[s])));
     values=next;if(delta<1e-10)break;
    }
    console.log("Value iteration:",{iterations:iteration,delta,values});
    for(const [state,actions] of Object.entries(mdp))if(Object.keys(actions).length){
     const scores=Object.fromEntries(Object.entries(actions).map(([a,items])=>[a,items.reduce((sum,[p,ns,r])=>sum+p*(r+gamma*values[ns]),0)]));
     console.log("State",state,"action values",scores);
    }
    console.log("The Bellman backup averages over possible next states; this teaching MDP is deterministic.");
}
function main() {
    try {
        console.log("AI / ML / DL LEARNING LAB | DAY 114: RL Fundamentals");
        console.log("=".repeat(78));
        runDemo();
        if (process.argv.includes("--json")) {
            console.log(JSON.stringify({day:114,topic:"RL Fundamentals",status:"completed",note:"Sample demonstration completed."},null,2));
        }
    } catch (error) {
        console.error("Input or calculation error:",error.message);
        process.exitCode=2;
    }
}
if (require.main === module) main();
module.exports = {runDemo, sigmoid, normalize, cosine, softmax};
