import java.util.*;
/**
 * Day 109: Generative Models
 * Understand how generative models learn data distributions, focusing on autoencoders, variational autoencoders, latent spaces and reconstruction loss.
 * Standard-library educational implementation. No external services are accessed.
 * Compile: javac day_109_generative_models.java
 * Run: java Day109Lab
 */
public class Day109Lab {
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
        double x=.80,mu=.50,logVar=-.40,epsilon=.25;
        double std=Math.exp(.5*logVar),z=mu+std*epsilon,xhat=sigmoid(1.2*z-.1);
        double bce=-(x*Math.log(xhat)+(1-x)*Math.log(1-xhat));
        double kl=-.5*(1+logVar-mu*mu-Math.exp(logVar));
        System.out.printf("input=%.3f mu=%.3f log_var=%.3f latent=%.4f reconstruction=%.4f%n",x,mu,logVar,z,xhat);
        System.out.printf("reconstruction_BCE=%.4f KL=%.4f VAE_loss=%.4f%n",bce,kl,bce+kl);
        System.out.println("The epsilon sample is independent noise; gradients flow through encoder parameters.");
    }
    public static void main(String[] args) {
        try {
            System.out.println("AI / ML / DL LEARNING LAB | DAY 109: Generative Models");
            System.out.println("=".repeat(78));
            runDemo();
        } catch (IllegalArgumentException | ArithmeticException error) {
            System.err.println("Input or calculation error: "+error.getMessage());
            System.exit(2);
        }
    }
}
