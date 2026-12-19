/*
 * Day 108: Vector Databases
 * Understand vector databases as storage and retrieval systems for dense embeddings, including similarity measures, approximate-nearest-neighbour indexes and metadata filters.
 * Standard-library educational implementation; no external services are called.
 * Build: g++ -std=c++17 -O2 -Wall -Wextra -pedantic day_108_vector_databases.cpp -o day_lab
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
  std::cout<<"AI / ML / DL LEARNING LAB | DAY 108: Vector Databases\n"<<std::string(78,'=')<<'\n';
  struct Doc { std::string id,text,category; std::vector<double> e; };
  std::vector<Doc> docs={
   {"doc-01","vector search retrieves semantic neighbours","engineering",{.90,.10,0,0}},
   {"doc-02","image encoders map pixels to vectors","vision",{.10,.90,0,0}},
   {"doc-03","nearest neighbour search ranks embeddings","engineering",{.82,.18,.05,0}},
   {"doc-04","reinforcement learning optimizes policies","research",{0,.05,.95,0}}
  };
  std::vector<double> query={.88,.12,.02,0};
  std::vector<std::pair<double,const Doc*>> ranked;
  for(const auto& d:docs) if(d.category=="engineering") ranked.push_back({cosine(query,d.e),&d});
  std::sort(ranked.begin(),ranked.end(),[](auto a,auto b){return a.first>b.first;});
  for(std::size_t i=0;i<std::min<std::size_t>(2,ranked.size());++i)
   std::cout<<i+1<<". "<<ranked[i].second->id<<" score="<<ranked[i].first<<" "<<ranked[i].second->text<<'\n';
  std::cout<<"Exact scan costs O(N*d); ANN indexes trade some recall for lower latency.\n";
  return 0;
 }catch(const std::exception& error){std::cerr<<"Input or calculation error: "<<error.what()<<'\n';return 2;}
}
