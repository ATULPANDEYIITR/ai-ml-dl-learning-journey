import java.util.*;
/**
 * Day 114: RL Fundamentals
 * Understand Markov decision processes, transition probabilities, rewards, value functions, policies and Bellman equations.
 * Standard-library educational implementation. No external services are accessed.
 * Compile: javac day_114_rl_fundamentals.java
 * Run: java Day114Lab
 */
public class Day114Lab {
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
        double gamma=.90;double[] v={0,0,0};int iteration=0;
        for(iteration=1;iteration<=50;iteration++){double[] next=v.clone();next[0]=Math.max(.20+gamma*v[1],1.0+gamma*v[2]);next[1]=Math.max(.80+gamma*v[2],.10+gamma*v[1]);next[2]=0;double delta=0;for(int i=0;i<3;i++)delta=Math.max(delta,Math.abs(next[i]-v[i]));v=next;if(delta<1e-10)break;}
        System.out.printf("Value iteration converged after %d sweeps%n",iteration);
        for(int s=0;s<3;s++)System.out.printf("V*(state %d)=%.5f%n",s,v[s]);
        System.out.printf("State 0 action values: safe=%.4f fast=%.4f%n",.20+gamma*v[1],1.0+gamma*v[2]);
        System.out.println("The optimality backup averages over next-state probabilities; this teaching MDP is deterministic.");
    }
    public static void main(String[] args) {
        try {
            System.out.println("AI / ML / DL LEARNING LAB | DAY 114: RL Fundamentals");
            System.out.println("=".repeat(78));
            runDemo();
        } catch (IllegalArgumentException | ArithmeticException error) {
            System.err.println("Input or calculation error: "+error.getMessage());
            System.exit(2);
        }
    }
}
