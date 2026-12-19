import java.util.*;
/**
 * Day 120: Capstone + Research Roadmap
 * Build an end-to-end AI system covering data preparation, training, evaluation, deployment, monitoring and a structured research specialization roadmap.
 * Standard-library educational implementation. No external services are accessed.
 * Compile: javac day_120_capstone_research_roadmap.java
 * Run: java Day120Lab
 */
public class Day120Lab {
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
        List<double[]> data=new ArrayList<>();for(int x=0;x<10;x++){double noise=x%3==0?-.1:(x%3==1?.1:0);data.add(new double[]{x,2*x+1+noise});}
        double w=0,b=0,lr=.01;for(int epoch=0;epoch<2000;epoch++){double gw=0,gb=0;for(int i=0;i<6;i++){double[] row=data.get(i);double e=w*row[0]+b-row[1];gw+=2*e*row[0]/6;gb+=2*e/6;}w-=lr*gw;b-=lr*gb;}
        double[] rmse=new double[3];int[][] ranges={{0,6},{6,8},{8,10}};for(int k=0;k<3;k++){double total=0;for(int i=ranges[k][0];i<ranges[k][1];i++){double[] row=data.get(i);double e=w*row[0]+b-row[1];total+=e*e;}rmse[k]=Math.sqrt(total/(ranges[k][1]-ranges[k][0]));}
        System.out.printf("model y=%.4fx+%.4f epochs=2000%ntrain_RMSE=%.5f validation_RMSE=%.5f test_RMSE=%.5f%n",w,b,rmse[0],rmse[1],rmse[2]);
        System.out.println("Deployment gate="+(rmse[1]<.20&&rmse[2]<.20?"APPROVED":"REJECTED"));
        System.out.println("Research cycle: question -> baseline -> controlled experiment -> evaluation -> reproduction -> communication.");
    }
    public static void main(String[] args) {
        try {
            System.out.println("AI / ML / DL LEARNING LAB | DAY 120: Capstone + Research Roadmap");
            System.out.println("=".repeat(78));
            runDemo();
        } catch (IllegalArgumentException | ArithmeticException error) {
            System.err.println("Input or calculation error: "+error.getMessage());
            System.exit(2);
        }
    }
}
