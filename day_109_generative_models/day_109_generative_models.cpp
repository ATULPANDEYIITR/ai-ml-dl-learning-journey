/*
 * Day 109: Generative Models
 * Understand how generative models learn data distributions, focusing on autoencoders, variational autoencoders, latent spaces and reconstruction loss.
 * Standard-library educational implementation; no external services are called.
 * Build: g++ -std=c++17 -O2 -Wall -Wextra -pedantic day_109_generative_models.cpp -o day_lab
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
  std::cout<<"AI / ML / DL LEARNING LAB | DAY 109: Generative Models\n"<<std::string(78,'=')<<'\n';
  double x=.80,mu=.50,logVar=-.40,epsilon=.25;
  double stddev=std::exp(.5*logVar),z=mu+stddev*epsilon;
  double xhat=sigmoid(1.2*z-.1);
  double bce=-(x*std::log(xhat)+(1-x)*std::log(1-xhat));
  double kl=-.5*(1+logVar-mu*mu-std::exp(logVar));
  std::cout<<"input="<<x<<" mu="<<mu<<" log_var="<<logVar<<" latent="<<z<<" reconstruction="<<xhat<<'\n';
  std::cout<<"reconstruction_BCE="<<bce<<" KL="<<kl<<" VAE_loss="<<bce+kl<<'\n';
  std::cout<<"The reparameterization trick keeps epsilon independent of learned encoder parameters.\n";
  return 0;
 }catch(const std::exception& error){std::cerr<<"Input or calculation error: "<<error.what()<<'\n';return 2;}
}
