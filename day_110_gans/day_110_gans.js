"use strict";
/**
 * Day 110: GANs
 * Understand generative adversarial networks through the generator-discriminator game, adversarial objectives, training alternation and mode-collapse diagnostics.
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
    const real=[0.8,1.0,1.2], noise=[-0.7,0.2,0.9];
    let generatorScale=0.25, discriminatorWeight=0.40, discriminatorBias=0.0;
    const lrD=0.08, lrG=0.04;
    for(let step=1;step<=6;step++){
      let fake=noise.map(z=>generatorScale*z);
      const dReal=real.map(x=>sigmoid(discriminatorWeight*x+discriminatorBias));
      const dFake=fake.map(x=>sigmoid(discriminatorWeight*x+discriminatorBias));
      const gradW=real.reduce((s,x,i)=>s+(dReal[i]-1)*x/real.length,0)+fake.reduce((s,x,i)=>s+dFake[i]*x/fake.length,0);
      const gradB=dReal.reduce((s,p)=>s+(p-1)/dReal.length,0)+dFake.reduce((s,p)=>s+p/dFake.length,0);
      discriminatorWeight-=lrD*gradW; discriminatorBias-=lrD*gradB;
      fake=noise.map(z=>generatorScale*z);
      const after=fake.map(x=>sigmoid(discriminatorWeight*x+discriminatorBias));
      const gradG=noise.reduce((s,z,i)=>s+(after[i]-1)*discriminatorWeight*z/noise.length,0);
      generatorScale-=lrG*gradG;
      const dLoss=-dReal.reduce((s,p)=>s+Math.log(Math.max(p,1e-9))/dReal.length,0)-after.reduce((s,p)=>s+Math.log(Math.max(1-p,1e-9))/after.length,0);
      const gLoss=-after.reduce((s,p)=>s+Math.log(Math.max(p,1e-9))/after.length,0);
      console.log({step,dLoss,gLoss,generatorScale:Number(generatorScale.toFixed(4)),discriminatorWeight:Number(discriminatorWeight.toFixed(4))});
    }
    console.log("Track sample diversity: a low loss does not guarantee that the generator avoids mode collapse.");
}
function main() {
    try {
        console.log("AI / ML / DL LEARNING LAB | DAY 110: GANs");
        console.log("=".repeat(78));
        runDemo();
        if (process.argv.includes("--json")) {
            console.log(JSON.stringify({day:110,topic:"GANs",status:"completed",note:"Sample demonstration completed."},null,2));
        }
    } catch (error) {
        console.error("Input or calculation error:",error.message);
        process.exitCode=2;
    }
}
if (require.main === module) main();
module.exports = {runDemo, sigmoid, normalize, cosine, softmax};
