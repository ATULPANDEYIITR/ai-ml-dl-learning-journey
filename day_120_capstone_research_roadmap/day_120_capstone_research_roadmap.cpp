/*
 * Day 120: Capstone + Research Roadmap
 * Build an end-to-end AI system covering data preparation, training, evaluation, deployment, monitoring and a structured research specialization roadmap.
 * Standard-library educational implementation; no external services are called.
 * Build: g++ -std=c++17 -O2 -Wall -Wextra -pedantic day_120_capstone_research_roadmap.cpp -o day_lab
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
  std::cout<<"AI / ML / DL LEARNING LAB | DAY 120: Capstone + Research Roadmap\n"<<std::string(78,'=')<<'\n';
  std::vector<std::pair<double,double>> data;for(int x=0;x<10;++x){double noise=(x%3==0?-.1:(x%3==1?.1:0));data.push_back({static_cast<double>(x),2.0*x+1+noise});}
  auto rmse=[](const auto& rows,double w,double b){double total=0;for(auto [x,y]:rows){double e=w*x+b-y;total+=e*e;}return std::sqrt(total/rows.size());};
  double w=0,b=0,lr=.01;
  for(int epoch=0;epoch<2000;++epoch){double gw=0,gb=0;for(int i=0;i<6;++i){auto [x,y]=data[i];double e=w*x+b-y;gw+=2*e*x/6;gb+=2*e/6;}w-=lr*gw;b-=lr*gb;}
  std::vector<std::pair<double,double>> train(data.begin(),data.begin()+6),validation(data.begin()+6,data.begin()+8),test(data.begin()+8,data.end());
  double tr=rmse(train,w,b),va=rmse(validation,w,b),te=rmse(test,w,b);
  std::cout<<"model y="<<w<<"x+"<<b<<" epochs=2000\ntrain_RMSE="<<tr<<" validation_RMSE="<<va<<" test_RMSE="<<te<<'\n';
  std::cout<<"Deployment gate="<<((va<.20&&te<.20)?"APPROVED":"REJECTED")<<'\n';
  std::cout<<"Research cycle: question -> baseline -> controlled experiment -> evaluation -> reproduction -> communication.\n";
  return 0;
 }catch(const std::exception& error){std::cerr<<"Input or calculation error: "<<error.what()<<'\n';return 2;}
}
