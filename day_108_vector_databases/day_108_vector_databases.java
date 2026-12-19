import java.util.*;
/**
 * Day 108: Vector Databases
 * Understand vector databases as storage and retrieval systems for dense embeddings, including similarity measures, approximate-nearest-neighbour indexes and metadata filters.
 * Standard-library educational implementation. No external services are accessed.
 * Compile: javac day_108_vector_databases.java
 * Run: java Day108Lab
 */
public class Day108Lab {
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
        record Doc(String id,String text,String category,double[] vector){}
        List<Doc> docs=List.of(new Doc("doc-01","vector search retrieves semantic neighbours","engineering",new double[]{.90,.10,0,0}),new Doc("doc-02","image encoders map pixels to vectors","vision",new double[]{.10,.90,0,0}),new Doc("doc-03","nearest neighbour search ranks embeddings","engineering",new double[]{.82,.18,.05,0}),new Doc("doc-04","reinforcement learning optimizes policies","research",new double[]{0,.05,.95,0}));
        double[] query={.88,.12,.02,0};
        List<Map.Entry<Double,Doc>> ranked=new ArrayList<>();
        for(Doc doc:docs)if(doc.category().equals("engineering"))ranked.add(Map.entry(cosine(query,doc.vector()),doc));
        ranked.sort((a,b)->Double.compare(b.getKey(),a.getKey()));
        for(int i=0;i<Math.min(2,ranked.size());i++)System.out.printf("%d. %s score=%.4f %s%n",i+1,ranked.get(i).getValue().id(),ranked.get(i).getKey(),ranked.get(i).getValue().text());
        System.out.println("Exact search is O(N*d); ANN indexes trade some recall for lower latency.");
    }
    public static void main(String[] args) {
        try {
            System.out.println("AI / ML / DL LEARNING LAB | DAY 108: Vector Databases");
            System.out.println("=".repeat(78));
            runDemo();
        } catch (IllegalArgumentException | ArithmeticException error) {
            System.err.println("Input or calculation error: "+error.getMessage());
            System.exit(2);
        }
    }
}
