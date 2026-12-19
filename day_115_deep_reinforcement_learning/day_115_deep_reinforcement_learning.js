"use strict";
/**
 * Day 115: Deep Reinforcement Learning
 * Understand deep reinforcement learning with Q-learning, Deep Q-Networks, replay buffers and target networks.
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
    const qValue=(w,s,a)=>w[a][0]+w[a][1]*s;
    const replay=[[0,1,0,1,false],[1,1,0,2,false],[2,1,1,3,true],[2,0,-0.1,1,false],[1,0,-0.1,0,false]];
    let online=[[0.05,0.01],[0.02,0.03]], target=online.map(x=>x.slice());
    const gamma=0.95,lr=0.03;
    for(let update=1;update<=30;update++){
     const [s,a,r,ns,done]=replay[(update-1)%replay.length];
     const y=done?r:r+gamma*Math.max(qValue(target,ns,0),qValue(target,ns,1));
     const error=y-qValue(online,s,a);
     online[a][0]+=lr*error;online[a][1]+=lr*error*s;
     if(update%5===0)target=online.map(x=>x.slice());
     if(update%10===0)console.log({update,tdError:error.toFixed(4),online,targetSynced:update%5===0});
    }
    console.log("Replay transitions:",replay.length,"Q(state=2):",[0,1].map(a=>qValue(online,2,a)));
    console.log("A full DQN replaces the linear approximator with a neural network and minibatch gradient descent.");
}
function main() {
    try {
        console.log("AI / ML / DL LEARNING LAB | DAY 115: Deep Reinforcement Learning");
        console.log("=".repeat(78));
        runDemo();
        if (process.argv.includes("--json")) {
            console.log(JSON.stringify({day:115,topic:"Deep Reinforcement Learning",status:"completed",note:"Sample demonstration completed."},null,2));
        }
    } catch (error) {
        console.error("Input or calculation error:",error.message);
        process.exitCode=2;
    }
}
if (require.main === module) main();
module.exports = {runDemo, sigmoid, normalize, cosine, softmax};
