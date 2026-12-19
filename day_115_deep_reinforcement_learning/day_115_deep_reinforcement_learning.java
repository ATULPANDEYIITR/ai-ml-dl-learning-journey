import java.util.*;
/**
 * Day 115: Deep Reinforcement Learning
 * Understand deep reinforcement learning with Q-learning, Deep Q-Networks, replay buffers and target networks.
 * Standard-library educational implementation. No external services are accessed.
 * Compile: javac day_115_deep_reinforcement_learning.java
 * Run: java Day115Lab
 */
public class Day115Lab {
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
        double[][] online={{.05,.01},{.02,.03}},target={{.05,.01},{.02,.03}};
        double[][] replay={{0,1,0,1,0},{1,1,0,2,0},{2,1,1,3,1},{2,0,-.1,1,0},{1,0,-.1,0,0}};
        for(int update=1;update<=30;update++){double[] t=replay[(update-1)%replay.length];int s=(int)t[0],a=(int)t[1],ns=(int)t[3];boolean done=t[4]==1;double y=done?t[2]:t[2]+.95*Math.max(target[0][0]+target[0][1]*ns,target[1][0]+target[1][1]*ns);double pred=online[a][0]+online[a][1]*s,error=y-pred;online[a][0]+=.03*error;online[a][1]+=.03*error*s;if(update%5==0)for(int i=0;i<2;i++)target[i]=online[i].clone();if(update%10==0)System.out.printf("update=%d TD_error=%.4f Q(s=2)=(%.4f,%.4f)%n",update,error,online[0][0]+2*online[0][1],online[1][0]+2*online[1][1]);}
        System.out.println("This uses a linear Q approximator; a full DQN uses a neural network and minibatch autodiff.");
    }
    public static void main(String[] args) {
        try {
            System.out.println("AI / ML / DL LEARNING LAB | DAY 115: Deep Reinforcement Learning");
            System.out.println("=".repeat(78));
            runDemo();
        } catch (IllegalArgumentException | ArithmeticException error) {
            System.err.println("Input or calculation error: "+error.getMessage());
            System.exit(2);
        }
    }
}
