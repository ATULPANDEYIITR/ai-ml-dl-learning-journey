/*
 * Day 113: Reinforcement Learning
 * Understand the reinforcement-learning loop involving agents, environments, states, actions, rewards and policies, and implement a small tabular Q-learning agent.
 * Standard-library educational implementation; no external services are called.
 * Build: g++ -std=c++17 -O2 -Wall -Wextra -pedantic day_113_reinforcement_learning.cpp -o day_lab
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
  std::cout<<"AI / ML / DL LEARNING LAB | DAY 113: Reinforcement Learning\n"<<std::string(78,'=')<<'\n';
  std::vector<std::array<double,2>> q(5,{0,0});
  std::mt19937 rng(7);std::uniform_real_distribution<double> uni(0,1);std::uniform_int_distribution<int> act(0,1);
  double epsilon=.20,alpha=.25,gamma=.95;
  auto step=[](int s,int a){int ns=a==0?std::max(0,s-1):std::min(4,s+1);return std::tuple<int,double,bool>(ns,ns==4?1.0:-.02,ns==4);};
  for(int ep=0;ep<80;++ep){int s=0;for(int k=0;k<12;++k){int a=uni(rng)<epsilon?act(rng):(q[s][0]>=q[s][1]?0:1);auto [ns,r,done]=step(s,a);double target=done?r:r+gamma*std::max(q[ns][0],q[ns][1]);q[s][a]+=alpha*(target-q[s][a]);s=ns;if(done)break;}epsilon=std::max(.03,epsilon*.97);}
  for(int s=0;s<5;++s)std::cout<<"state "<<s<<" Q(left,right)=("<<q[s][0]<<","<<q[s][1]<<")\n";
  int s=0;std::cout<<"Greedy route: "<<s;for(int i=0;i<8&&s!=4;++i){int a=q[s][0]>=q[s][1]?0:1;auto [ns,r,done]=step(s,a);s=ns;std::cout<<" -> "<<s;}std::cout<<'\n';
  std::cout<<"Use separate evaluation episodes and seeds; training reward is not an unbiased score.\n";
  return 0;
 }catch(const std::exception& error){std::cerr<<"Input or calculation error: "<<error.what()<<'\n';return 2;}
}
