import java.util.*;
/**
 * Day 118: Production AI
 * Understand how AI models are exposed through APIs and production serving systems, and how monitoring covers drift, latency, errors and scalability.
 * Standard-library educational implementation. No external services are accessed.
 * Compile: javac day_118_production_ai.java
 * Run: java Day118Lab
 */
public class Day118Lab {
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
        record Request(String id,double x,double latency,int label,double drift){}
        List<Request> requests=List.of(new Request("r1",.2,34,0,.10),new Request("r2",.8,41,1,.18),new Request("r3",1.4,125,1,.72),new Request("r4",.6,51,1,.22));
        List<Double> latencies=new ArrayList<>();int errors=0;double drift=0;
        for(Request r:requests){double p=sigmoid(1.7*r.x()-.2);int prediction=p>=.5?1:0;errors+=prediction!=r.label()?1:0;drift+=r.drift();latencies.add(r.latency());System.out.printf("%s prediction=%d probability=%.3f latency_ms=%.1f%n",r.id(),prediction,p,r.latency());}
        Collections.sort(latencies);double p95=latencies.get(Math.min(latencies.size()-1,(int)Math.ceil(.95*latencies.size())-1)),meanDrift=drift/requests.size(),errorRate=(double)errors/requests.size();
        System.out.printf("p95_latency_ms=%.1f error_rate=%.2f mean_drift=%.3f%n",p95,errorRate,meanDrift);
        System.out.println("Serving status="+(p95>100||meanDrift>.5?"ATTENTION":"HEALTHY"));
        System.out.println("Monitor latency percentiles; drift is a signal, not proof of quality degradation.");
    }
    public static void main(String[] args) {
        try {
            System.out.println("AI / ML / DL LEARNING LAB | DAY 118: Production AI");
            System.out.println("=".repeat(78));
            runDemo();
        } catch (IllegalArgumentException | ArithmeticException error) {
            System.err.println("Input or calculation error: "+error.getMessage());
            System.exit(2);
        }
    }
}
