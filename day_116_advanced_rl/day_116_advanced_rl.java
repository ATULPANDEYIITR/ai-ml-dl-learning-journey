import java.util.*;
/**
 * Day 116: Advanced RL
 * Understand policy-gradient reinforcement learning, Actor-Critic methods, Proximal Policy Optimization and the exploration-exploitation balance.
 * Standard-library educational implementation. No external services are accessed.
 * Compile: javac day_116_advanced_rl.java
 * Run: java Day116Lab
 */
public class Day116Lab {
    static double sigmoid(double x) {
        if (x >= 0) { double z=Math.exp(-x); return 1/(1+z); }
        double z=Math.exp(x); return z/(1+z);
    }
    static double[] normalize(double[] v) {
        double sum=0; for(double x:v) sum+=x*x;
        double norm=Math.sqrt(sum), out[]=v.clone();
        if(norm>0) for(int i=0;i<out.length;i++) out[i]/=norm;
        else Arrays.fill(out,0);
        return out;
    }
    static double cosine(double[] a,double[] b) {
        if(a.length!=b.length) throw new IllegalArgumentException("Vector dimensions differ.");
        double dot=0,aa=0,bb=0;
        for(int i=0;i<a.length;i++){dot+=a[i]*b[i];aa+=a[i]*a[i];bb+=b[i]*b[i];}
        double denom=Math.sqrt(aa*bb); return denom==0?0:dot/denom;
    }
    static double[] softmax(double[] x) {
        if(x.length==0) throw new IllegalArgumentException("Softmax input is empty.");
        double max=Arrays.stream(x).max().orElse(0),sum=0,out[]=new double[x.length];
        for(int i=0;i<x.length;i++){out[i]=Math.exp(x[i]-max);sum+=out[i];}
        for(int i=0;i<x.length;i++)out[i]/=sum;
        return out;
    }
    static void runDemo() {
        double[] logits={0,0};double critic=.35,actorLR=.15,criticLR=.10,clip=.20;int[] actions={0,1,0,0};double[] rewards={1,.2,.9,1};
        for(int step=0;step<actions.length;step++){int action=actions[step];double[] old=softmax(logits);double oldP=old[action],adv=rewards[step]-critic;for(int i=0;i<2;i++)logits[i]+=actorLR*adv*((i==action?1:0)-old[i]);critic+=criticLR*adv;double newP=softmax(logits)[action],ratio=newP/oldP,clipped=Math.max(1-clip,Math.min(1+clip,ratio)),objective=Math.min(ratio*adv,clipped*adv);System.out.printf("step=%d advantage=%.3f ratio=%.3f clipped_objective=%.4f%n",step+1,adv,ratio,objective);}
        System.out.println("Actor updates policy; critic estimates value; PPO clipping controls update size.");
    }
    public static void main(String[] args) {
        try {
            System.out.println("AI / ML / DL LEARNING LAB | DAY 116: Advanced RL");
            System.out.println("=".repeat(78));
            runDemo();
        } catch (IllegalArgumentException | ArithmeticException error) {
            System.err.println("Input or calculation error: "+error.getMessage());
            System.exit(2);
        }
    }
}
