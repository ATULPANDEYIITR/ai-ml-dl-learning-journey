import java.util.*;
/**
 * Day 113: Reinforcement Learning
 * Understand the reinforcement-learning loop involving agents, environments, states, actions, rewards and policies, and implement a small tabular Q-learning agent.
 * Standard-library educational implementation. No external services are accessed.
 * Compile: javac day_113_reinforcement_learning.java
 * Run: java Day113Lab
 */
public class Day113Lab {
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
        double[][] q=new double[5][2];Random random=new Random(7);double epsilon=.20,alpha=.25,gamma=.95;
        for(int ep=0;ep<80;ep++){int state=0;for(int k=0;k<12;k++){int action=random.nextDouble()<epsilon?random.nextInt(2):(q[state][0]>=q[state][1]?0:1);int next=action==0?Math.max(0,state-1):Math.min(4,state+1);double reward=next==4?1:-.02;boolean done=next==4;double target=done?reward:reward+gamma*Math.max(q[next][0],q[next][1]);q[state][action]+=alpha*(target-q[state][action]);state=next;if(done)break;}epsilon=Math.max(.03,epsilon*.97);}
        for(int s=0;s<5;s++)System.out.printf("state=%d Q(left,right)=(%.3f,%.3f)%n",s,q[s][0],q[s][1]);
        int state=0;StringBuilder route=new StringBuilder("0");for(int i=0;i<8&&state!=4;i++){int a=q[state][0]>=q[state][1]?0:1;state=a==0?Math.max(0,state-1):Math.min(4,state+1);route.append(" -> ").append(state);}
        System.out.println("Greedy route: "+route);
        System.out.println("Use separate fixed-policy evaluation episodes and multiple seeds.");
    }
    public static void main(String[] args) {
        try {
            System.out.println("AI / ML / DL LEARNING LAB | DAY 113: Reinforcement Learning");
            System.out.println("=".repeat(78));
            runDemo();
        } catch (IllegalArgumentException | ArithmeticException error) {
            System.err.println("Input or calculation error: "+error.getMessage());
            System.exit(2);
        }
    }
}
