// CPU-only regression for the global distribution. No live weights or RPC.
#include "sample231.hpp"
#include <cassert>
#include <cstdio>
#include <numeric>

namespace {
int oracle(const std::vector<float>& logits, float t, float p, double u) {
    std::vector<int> order(logits.size());
    std::iota(order.begin(),order.end(),0);
    std::stable_sort(order.begin(),order.end(),[&](int a,int b){return logits[a]>logits[b];});
    if(!t) return order[0];
    const long double peak=logits[order[0]];
    const auto weight=[&](int i){return std::exp((logits[i]-peak)/t);};
    long double mass=0.;
    for(auto i:order) mass+=weight(i);
    if(p<1.f){
        long double prefix=0.;
        size_t k=0;
        while(k<order.size() && prefix<p*mass) prefix+=weight(order[k++]);
        order.resize(k);
        mass=prefix;
    }else std::iota(order.begin(),order.end(),0);
    const long double cut=u*mass;
    long double cdf=0.;
    for(int i:order) if(cut<(cdf+=weight(i))) return i;
    assert(false);
    return -1;
}
}
int main(){
    using namespace sample231;
    constexpr size_t n=129280;
    std::mt19937_64 random(231);
    size_t checks=0;
    for(const size_t length:{size_t(5),size_t(53),n}){
        std::vector<float> logits(length);
        for(float t:{0.f,0.07f,0.8f,1.f,2.f}){
            for(float p:{1.f,0.99999f,0.95f,0.5f,0.00001f}){
                for(int trial=0;trial<(length==n?4:100);++trial){
                    for(auto &x:logits) x=float(int(random()%480)-400)*0.0625f;
                    if(trial%3==0) logits[0]=-INFINITY;
                    if(length==n) for(int shard=0;shard<8;++shard)
                        logits[shard*n/8+n/8-1]=trial==1?10.f:(shard==trial+4?18.f:7.f);
                    const double u=double(random()>>11)*0x1p-53;
                    assert(draw(logits.data(),length,t,p,u)==oracle(logits,t,p,u));
                    ++checks;
                }
            }
        }
    }
    const float ties[]={-INFINITY,9,9,9,9};
    assert(draw(ties,5,1.f,0.25f,0.99999)==1);
    assert(draw(ties,5,1.f,0.5f,0.5)==2);
    assert(draw(ties,5,1.f,1.f,0.0)==1);
    assert(draw(ties,5,1.f,1.f,0.99999)==4);
    int rejected=0;
    for(auto bad:{NAN,INFINITY,-INFINITY}){
        try{(void)draw(&bad,1,1,1,0.1);}
        catch(const std::invalid_argument&){++rejected;}
    }
    assert(rejected==3 && !valid(-1,1) && !valid(0,0) && !valid(1,1.1f));
    Stream a,b;
    a.start(1,.9f); b.start(1,.9f);
    a.rng.seed(231); b.rng.seed(231);
    for(int k=0;k<256;++k) assert(a.sample(ties,5)==b.sample(ties,5));
    a.start(0,1);
    assert(!a.enabled() && b.enabled());
    // Prove the shortcut returns the exact reference selection, including
    // ties and tiny tails, and otherwise falls back using the same uniform.
    std::vector<float> sharp(n,-25.f);
    int hits=0, full=0;
    for(int trial=0;trial<22;++trial){
        for(auto &x:sharp)x=-16.1f-float(random()%1500)/100.f;
        if(trial==0)std::fill(sharp.begin(),sharp.end(),-INFINITY);
        if(trial==1)std::fill(sharp.begin(),sharp.end(),-2.f);
        sharp[n/2]=0.f;
        if(trial>=2)for(int j=0;j<trial*3;++j)sharp[random()%n]=-float(random()%84)/10.f;
        sharp[0]=trial%2?-INFINITY:-0.f;
        sharp[n-1]=trial%2?0.f:-16.f;
        const int head=maximum(sharp.data(),n);
        for(float t:{.3f,1.f,2.f}){
            for(float p:{1.f,.99999f,.95f,.00001f}){
                for(double unit:{0.,std::nextafter(1.,0.),double(random()>>11)*0x1p-53}){
                    const int fast=bounded(sharp.data(),n,t,p,unit,head);
                    const int ref=draw(sharp.data(),n,t,p,unit);
                    if(fast>=0){++hits;assert(fast==ref);}
                    else ++full;
                    assert(checked(sharp.data(),n,t,p,unit,head)==ref);
                }
            }
        }
    }
    assert(hits>100 && full>100);
    sharp.assign(n,-30.f);
    sharp[0]=sharp[n-1]=0.f;
    try{(void)checked(sharp.data(),n,1.f,1.f,.5,n-1); assert(false);}
    catch(const std::runtime_error&){}
    for(float x:{NAN,INFINITY}){
        sharp[n-2]=x;
        try{(void)checked(sharp.data(),n,1.f,1.f,.2,0); assert(false);}
        catch(const std::invalid_argument&){}
    }
    std::printf("bounded choice %d certified, %d full reference, zero differences\n",hits,full);
    std::printf("sampling231 %zu oracle checks including 100 full vocabulary draws, ties, masks and stream lifetime OK\n",checks);
}
