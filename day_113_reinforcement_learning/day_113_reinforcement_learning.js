"use strict";
/**
 * Day 113: Reinforcement Learning
 * Understand the reinforcement-learning loop involving agents, environments, states, actions, rewards and policies, and implement a small tabular Q-learning agent.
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
    let seed=7;
    function rand(){seed=(seed*16807)%2147483647;return (seed-1)/2147483646;}
    const q=Array.from({length:5},()=>[0,0]);
    let epsilon=0.20, alpha=0.25, gamma=0.95;
    function transition(s,a){const ns=a===0?Math.max(0,s-1):Math.min(4,s+1);return [ns,ns===4?1:-0.02,ns===4];}
    for(let episode=0;episode<80;episode++){
     let state=0;
     for(let step=0;step<12;step++){
      const action=rand()<epsilon?Math.floor(rand()*2):(q[state][0]>=q[state][1]?0:1);
      const [next,reward,done]=transition(state,action);
      const target=done?reward:reward+gamma*Math.max(...q[next]);
      q[state][action]+=alpha*(target-q[state][action]);
      state=next;if(done)break;
     }
     epsilon=Math.max(0.03,epsilon*0.97);
    }
    console.log("Q table (left,right):", q.map(row => row.map(v => Number(v.toFixed(3)))));
    let state=0,route=[0];
    for(let i=0;i<8&&state!==4;i++){const a=q[state][0]>=q[state][1]?0:1;state=transition(state,a)[0];route.push(state);}
    console.log("Greedy route:",route.join(" -> "));
    console.log("Evaluate a fixed policy on separate runs; do not report training reward as unbiased performance.");
}
function main() {
    try {
        console.log("AI / ML / DL LEARNING LAB | DAY 113: Reinforcement Learning");
        console.log("=".repeat(78));
        runDemo();
        if (process.argv.includes("--json")) {
            console.log(JSON.stringify({day:113,topic:"Reinforcement Learning",status:"completed",note:"Sample demonstration completed."},null,2));
        }
    } catch (error) {
        console.error("Input or calculation error:",error.message);
        process.exitCode=2;
    }
}
if (require.main === module) main();
module.exports = {runDemo, sigmoid, normalize, cosine, softmax};
