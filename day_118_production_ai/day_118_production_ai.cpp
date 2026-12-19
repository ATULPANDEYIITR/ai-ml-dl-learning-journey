/*
 * Day 118: Production AI
 * Understand how AI models are exposed through APIs and production serving systems, and how monitoring covers drift, latency, errors and scalability.
 * Standard-library educational implementation; no external services are called.
 * Build: g++ -std=c++17 -O2 -Wall -Wextra -pedantic day_118_production_ai.cpp -o day_lab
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
  std::cout<<"AI / ML / DL LEARNING LAB | DAY 118: Production AI\n"<<std::string(78,'=')<<'\n';
  struct Request{std::string id;double x,latency,label,drift;};std::vector<Request> req={{"r1",.2,34,0,.10},{"r2",.8,41,1,.18},{"r3",1.4,125,1,.72},{"r4",.6,51,1,.22}};
  std::vector<double> latencies;int errors=0;double drift=0;
  for(const auto& r:req){double p=sigmoid(1.7*r.x-.2);int pred=p>=.5;errors+=pred!=r.label;drift+=r.drift;latencies.push_back(r.latency);std::cout<<r.id<<" prediction="<<pred<<" probability="<<p<<" latency_ms="<<r.latency<<'\n';}
  std::sort(latencies.begin(),latencies.end());double p95=latencies[std::min(latencies.size()-1,static_cast<std::size_t>(std::ceil(.95*latencies.size())-1))];double meanDrift=drift/req.size(),errorRate=static_cast<double>(errors)/req.size();
  std::cout<<"p95_latency_ms="<<p95<<" prediction_error_rate="<<errorRate<<" mean_drift="<<meanDrift<<'\n';
  std::cout<<"Serving status="<<((p95>100||meanDrift>.5)?"ATTENTION":"HEALTHY")<<'\n';
  std::cout<<"Monitor percentiles; drift is a warning signal and should be checked against outcomes.\n";
  return 0;
 }catch(const std::exception& error){std::cerr<<"Input or calculation error: "<<error.what()<<'\n';return 2;}
}
