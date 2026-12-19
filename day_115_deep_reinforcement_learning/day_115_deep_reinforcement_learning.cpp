/*
 * Day 115: Deep Reinforcement Learning
 * Understand deep reinforcement learning with Q-learning, Deep Q-Networks, replay buffers and target networks.
 * Standard-library educational implementation; no external services are called.
 * Build: g++ -std=c++17 -O2 -Wall -Wextra -pedantic day_115_deep_reinforcement_learning.cpp -o day_lab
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
  std::cout<<"AI / ML / DL LEARNING LAB | DAY 115: Deep Reinforcement Learning\n"<<std::string(78,'=')<<'\n';
  auto q=[](const std::array<std::array<double,2>,2>& w,int s,int a){return w[a][0]+w[a][1]*s;};
  using T=std::tuple<int,int,double,int,bool>;
  std::vector<T> replay={{0,1,0,1,false},{1,1,0,2,false},{2,1,1,3,true},{2,0,-.1,1,false},{1,0,-.1,0,false}};
  std::array<std::array<double,2>,2> online={{{.05,.01},{.02,.03}}},target=online;
  for(int i=1;i<=30;++i){auto [s,a,r,ns,done]=replay[(i-1)%replay.size()];double y=done?r:r+.95*std::max(q(target,ns,0),q(target,ns,1));double error=y-q(online,s,a);online[a][0]+=.03*error;online[a][1]+=.03*error*s;if(i%5==0)target=online;if(i%10==0)std::cout<<"update="<<i<<" TD_error="<<error<<" Q(s=2)=("<<q(online,2,0)<<","<<q(online,2,1)<<")\n";}
  std::cout<<"Replay samples="<<replay.size()<<". Full DQN uses a neural network, minibatches and framework autodiff.\n";
  return 0;
 }catch(const std::exception& error){std::cerr<<"Input or calculation error: "<<error.what()<<'\n';return 2;}
}
