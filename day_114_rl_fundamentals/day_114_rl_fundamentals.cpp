/*
 * Day 114: RL Fundamentals
 * Understand Markov decision processes, transition probabilities, rewards, value functions, policies and Bellman equations.
 * Standard-library educational implementation; no external services are called.
 * Build: g++ -std=c++17 -O2 -Wall -Wextra -pedantic day_114_rl_fundamentals.cpp -o day_lab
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
  std::cout<<"AI / ML / DL LEARNING LAB | DAY 114: RL Fundamentals\n"<<std::string(78,'=')<<'\n';
  const double gamma=.90;std::array<double,3> v={0,0,0};
  struct Outcome{int next;double reward;}; // probabilities are 1.0 in this deterministic example
  for(int it=0;it<50;++it){auto next=v;next[0]=std::max(.20+gamma*v[1],1.0+gamma*v[2]);next[1]=std::max(.80+gamma*v[2],.10+gamma*v[1]);next[2]=0;double delta=0;for(int i=0;i<3;++i)delta=std::max(delta,std::abs(next[i]-v[i]));v=next;if(delta<1e-10){std::cout<<"Converged after "<<it+1<<" sweeps, delta="<<delta<<'\n';break;}}
  for(int s=0;s<3;++s)std::cout<<"V*(state "<<s<<")="<<v[s]<<'\n';
  std::cout<<"State 0 action values: safe="<<.20+gamma*v[1]<<" fast="<<1.0+gamma*v[2]<<'\n';
  std::cout<<"Bellman optimality backup averages over next-state probabilities; this example is deterministic.\n";
  return 0;
 }catch(const std::exception& error){std::cerr<<"Input or calculation error: "<<error.what()<<'\n';return 2;}
}
