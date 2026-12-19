/*
 * Day 110: GANs
 * Understand generative adversarial networks through the generator-discriminator game, adversarial objectives, training alternation and mode-collapse diagnostics.
 * Standard-library educational implementation; no external services are called.
 * Build: g++ -std=c++17 -O2 -Wall -Wextra -pedantic day_110_gans.cpp -o day_lab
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
  std::cout<<"AI / ML / DL LEARNING LAB | DAY 110: GANs\n"<<std::string(78,'=')<<'\n';
  std::vector<double> real={.8,1.0,1.2},noise={-.7,.2,.9};
  double g=.25,w=.40,b=0,lrD=.08,lrG=.04;
  for(int step=1;step<=6;++step){
   std::vector<double> fake;for(double z:noise)fake.push_back(g*z);
   double gw=0,gb=0,dreal=0,dfake=0;
   for(double x:real){double p=sigmoid(w*x+b);gw+=(p-1)*x/real.size();gb+=(p-1)/real.size();dreal+=-std::log(std::max(p,1e-9))/real.size();}
   for(double x:fake){double p=sigmoid(w*x+b);gw+=p*x/fake.size();gb+=p/fake.size();dfake+=-std::log(std::max(1-p,1e-9))/fake.size();}
   w-=lrD*gw;b-=lrD*gb;
   double gg=0,gloss=0;for(double z:noise){double p=sigmoid(w*g*z+b);gg+=(p-1)*w*z/noise.size();gloss+=-std::log(std::max(p,1e-9))/noise.size();}
   g-=lrG*gg;
   std::cout<<"step="<<step<<" D_loss="<<dreal+dfake<<" G_loss="<<gloss<<" generator_scale="<<g<<'\n';
  }
  std::cout<<"Monitor diversity as well as loss: a low loss does not rule out mode collapse.\n";
  return 0;
 }catch(const std::exception& error){std::cerr<<"Input or calculation error: "<<error.what()<<'\n';return 2;}
}
