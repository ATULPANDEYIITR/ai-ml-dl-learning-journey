/*
 * Day 111: Diffusion Models
 * Understand diffusion models by following the forward corruption process and reverse denoising process, including noise schedules and timestep conditioning.
 * Standard-library educational implementation; no external services are called.
 * Build: g++ -std=c++17 -O2 -Wall -Wextra -pedantic day_111_diffusion_models.cpp -o day_lab
 */
#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

double sigmoid(double x){if(x>=0){double z=std::exp(-x);return 1/(1+z);}double z=std::exp(x);return z/(1+z);}
std::vector<double> normalize(const std::vector<double>& v){double n=0;for(double x:v)n+=x*x;n=std::sqrt(n);std::vector<double> out=v;if(n>0)for(double& x:out)x/=n;else std::fill(out.begin(),out.end(),0);return out;}
double cosine(const std::vector<double>& a,const std::vector<double>& b){if(a.size()!=b.size())throw std::invalid_argument("Embedding dimensions differ.");double dot=0,na=0,nb=0;for(std::size_t i=0;i<a.size();++i){dot+=a[i]*b[i];na+=a[i]*a[i];nb+=b[i]*b[i];}double d=std::sqrt(na*nb);return d?dot/d:0;}
std::vector<double> softmax(const std::vector<double>& x){if(x.empty())throw std::invalid_argument("Softmax input is empty.");double m=*std::max_element(x.begin(),x.end()),sum=0;std::vector<double> out;for(double v:x){out.push_back(std::exp(v-m));sum+=out.back();}for(double& v:out)v/=sum;return out;}

int main(){
 try{
  std::cout<<std::fixed<<std::setprecision(4);
  std::cout<<"AI / ML / DL LEARNING LAB | DAY 111: Diffusion Models\n"<<std::string(78,'=')<<'\n';
  double x0=.75,predictedNoise=.30;
  double alpha[]={.90,.75,.60},bar[]={.90,.675,.405};
  for(int i=0;i<3;++i){
   double noise=.35,xt=std::sqrt(bar[i])*x0+std::sqrt(1-bar[i])*noise;
   double estimate=(xt-std::sqrt(1-bar[i])*predictedNoise)/std::sqrt(bar[i]);
   double previous=i==0?1:bar[i-1];
   double xprev=std::sqrt(previous)*estimate+std::sqrt(1-previous)*predictedNoise;
   std::cout<<"t="<<i+1<<" alpha="<<alpha[i]<<" alpha_bar="<<bar[i]<<" x_t="<<xt<<" estimated_x0="<<estimate<<" reverse_step="<<xprev<<'\n';
  }
  std::cout<<"A trained denoiser estimates noise conditioned on timestep; the schedule sets signal-to-noise.\n";
  return 0;
 }catch(const std::exception& error){std::cerr<<"Input or calculation error: "<<error.what()<<'\n';return 2;}
}
