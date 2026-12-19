import java.util.*;
/**
 * Day 117: MLOps
 * Understand operational practices for model versioning, experiment tracking, reproducibility, model registries and controlled deployment.
 * Standard-library educational implementation. No external services are accessed.
 * Compile: javac day_117_mlops.java
 * Run: java Day117Lab
 */
public class Day117Lab {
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
        record Run(String id,String dataset,String code,String artifact,int seed,double accuracy,double latency){}
        List<Run> runs=List.of(new Run("run-001","dataset-v3","git:7a12c9e","sha256:abc001",11,.91,42),new Run("run-002","dataset-v3","git:7a12c9e","sha256:abc002",11,.94,48),new Run("run-003","dataset-v2","git:1f90a2d","sha256:abc003",19,.96,91));
        Run champion=null;for(Run r:runs){boolean eligible=!r.dataset().isBlank()&&!r.code().isBlank()&&!r.artifact().isBlank()&&r.accuracy()>=.93&&r.latency()<=70;System.out.printf("%s eligible=%s accuracy=%.2f latency=%.1f%n",r.id(),eligible,r.accuracy(),r.latency());if(eligible&&(champion==null||r.accuracy()>champion.accuracy()))champion=r;}
        if(champion!=null)System.out.println("Registry promotion: version=1 run="+champion.id()+" artifact="+champion.artifact()+" stage=Production");else System.out.println("No run passed promotion gates.");
        System.out.println("Lineage binds dataset, source revision, random seed, metrics and artifact checksum.");
    }
    public static void main(String[] args) {
        try {
            System.out.println("AI / ML / DL LEARNING LAB | DAY 117: MLOps");
            System.out.println("=".repeat(78));
            runDemo();
        } catch (IllegalArgumentException | ArithmeticException error) {
            System.err.println("Input or calculation error: "+error.getMessage());
            System.exit(2);
        }
    }
}
