import java.util.*;
/**
 * Day 110: GANs
 * Understand generative adversarial networks through the generator-discriminator game, adversarial objectives, training alternation and mode-collapse diagnostics.
 * Standard-library educational implementation. No external services are accessed.
 * Compile: javac day_110_gans.java
 * Run: java Day110Lab
 */
public class Day110Lab {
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
        double[] real={.8,1.0,1.2},noise={-.7,.2,.9};double g=.25,w=.40,b=0,lrD=.08,lrG=.04;
        for(int step=1;step<=6;step++){
         double gw=0,gb=0,dReal=0,dFake=0;
         for(double x:real){double p=sigmoid(w*x+b);gw+=(p-1)*x/real.length;gb+=(p-1)/real.length;dReal-=Math.log(Math.max(p,1e-9))/real.length;}
         double[] fake=new double[noise.length];for(int i=0;i<noise.length;i++)fake[i]=g*noise[i];
         for(double x:fake){double p=sigmoid(w*x+b);gw+=p*x/fake.length;gb+=p/fake.length;dFake-=Math.log(Math.max(1-p,1e-9))/fake.length;}
         w-=lrD*gw;b-=lrD*gb;double gg=0,gLoss=0;
         for(double z:noise){double p=sigmoid(w*g*z+b);gg+=(p-1)*w*z/noise.length;gLoss-=Math.log(Math.max(p,1e-9))/noise.length;}
         g-=lrG*gg;System.out.printf("step=%d D_loss=%.4f G_loss=%.4f generator_scale=%.4f%n",step,dReal+dFake,gLoss,g);
        }
        System.out.println("Monitor diversity as well as loss; GANs can suffer mode collapse.");
    }
    public static void main(String[] args) {
        try {
            System.out.println("AI / ML / DL LEARNING LAB | DAY 110: GANs");
            System.out.println("=".repeat(78));
            runDemo();
        } catch (IllegalArgumentException | ArithmeticException error) {
            System.err.println("Input or calculation error: "+error.getMessage());
            System.exit(2);
        }
    }
}
