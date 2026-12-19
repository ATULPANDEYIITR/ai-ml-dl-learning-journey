import java.util.*;
/**
 * Day 112: Multimodal AI
 * Understand systems that learn from and connect multiple data modalities, especially vision-language representations, image-text alignment and multimodal embeddings.
 * Standard-library educational implementation. No external services are accessed.
 * Compile: javac day_112_multimodal_ai.java
 * Run: java Day112Lab
 */
public class Day112Lab {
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
        double[] text=normalize(new double[]{.80,.10,.20,0}),image=normalize(new double[]{.75,.15,.25,.05}),other=normalize(new double[]{0,.10,.90,.20});
        double positive=cosine(text,image),negative=cosine(text,other),temperature=.10;
        double loss=Math.log1p(Math.exp(-(positive-negative)/temperature));
        double[] fused=new double[text.length];for(int i=0;i<text.length;i++)fused[i]=.5*(text[i]+image[i]);fused=normalize(fused);
        System.out.printf("matched_similarity=%.4f unmatched_similarity=%.4f contrastive_loss=%.6f%n",positive,negative,loss);
        System.out.println("Fused normalized vector: "+Arrays.toString(fused));
        System.out.println("Shared embedding spaces support cross-modal retrieval.");
    }
    public static void main(String[] args) {
        try {
            System.out.println("AI / ML / DL LEARNING LAB | DAY 112: Multimodal AI");
            System.out.println("=".repeat(78));
            runDemo();
        } catch (IllegalArgumentException | ArithmeticException error) {
            System.err.println("Input or calculation error: "+error.getMessage());
            System.exit(2);
        }
    }
}
