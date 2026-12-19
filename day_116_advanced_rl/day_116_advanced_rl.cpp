/*
 * Day 116: Advanced RL
 * Understand policy-gradient reinforcement learning, Actor-Critic methods, Proximal Policy Optimization and the exploration-exploitation balance.
 * Standard-library educational implementation; no external services are called.
 * Build: g++ -std=c++17 -O2 -Wall -Wextra -pedantic day_116_advanced_rl.cpp -o day_lab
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
  std::cout<<"AI / ML / DL LEARNING LAB | DAY 116: Advanced RL\n"<<std::string(78,'=')<<'\n';
  std::vector<double> logits={0,0};double critic=.35,actorLR=.15,criticLR=.10,clip=.20;
  std::vector<std::pair<int,double>> rollout={{0,1.0},{1,.2},{0,.9},{0,1.0}};
  for(std::size_t step=0;step<rollout.size();++step){auto [action,reward]=rollout[step];auto old=softmax(logits);double oldP=old[action],adv=reward-critic;for(int i=0;i<2;++i)logits[i]+=actorLR*adv*((i==action?1.0:0.0)-old[i]);critic+=criticLR*adv;double newP=softmax(logits)[action],ratio=newP/oldP,clipped=std::clamp(ratio,1-clip,1+clip),objective=std::min(ratio*adv,clipped*adv);std::cout<<"step="<<step+1<<" advantage="<<adv<<" ratio="<<ratio<<" clipped_objective="<<objective<<'\n';}
  std::cout<<"Actor updates policy; critic estimates value; PPO clipping constrains update incentives.\n";
  return 0;
 }catch(const std::exception& error){std::cerr<<"Input or calculation error: "<<error.what()<<'\n';return 2;}
}
