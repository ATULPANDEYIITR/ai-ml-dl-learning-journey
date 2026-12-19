import java.util.*;
/**
 * Day 111: Diffusion Models
 * Understand diffusion models by following the forward corruption process and reverse denoising process, including noise schedules and timestep conditioning.
 * Standard-library educational implementation. No external services are accessed.
 * Compile: javac day_111_diffusion_models.java
 * Run: java Day111Lab
 */
public class Day111Lab {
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
        double x0=.75,predictedNoise=.30;double[] alpha={.90,.75,.60},bar={.90,.675,.405};
        for(int i=0;i<3;i++){double noise=.35,xt=Math.sqrt(bar[i])*x0+Math.sqrt(1-bar[i])*noise;double estimate=(xt-Math.sqrt(1-bar[i])*predictedNoise)/Math.sqrt(bar[i]);double previous=i==0?1:bar[i-1];double xprev=Math.sqrt(previous)*estimate+Math.sqrt(1-previous)*predictedNoise;System.out.printf("t=%d alpha=%.3f alpha_bar=%.3f x_t=%.4f estimated_x0=%.4f reverse_step=%.4f%n",i+1,alpha[i],bar[i],xt,estimate,xprev);}
        System.out.println("A trained denoiser estimates noise conditioned on timestep.");
    }
    public static void main(String[] args) {
        try {
            System.out.println("AI / ML / DL LEARNING LAB | DAY 111: Diffusion Models");
            System.out.println("=".repeat(78));
            runDemo();
        } catch (IllegalArgumentException | ArithmeticException error) {
            System.err.println("Input or calculation error: "+error.getMessage());
            System.exit(2);
        }
    }
}
