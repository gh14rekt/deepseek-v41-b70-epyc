#pragma once
// Compile the actual transport and admission loop against a strict host double.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <cmath>
#include <array>
#include <string>
#include <vector>
#include <cassert>
#ifdef OWN_LAB_SUFFIX195
#include "suffix195.hpp"
#ifdef OWN_LAB_CONE235
#include "cone235.hpp"
#endif
#ifdef OWN_LAB_SAMPLE231
#include "sample231.hpp"
#endif
#include <chrono>
#endif
#ifdef OWN_LAB_COPY277
#include "copy277.hpp"
#endif
#include "kv83.hpp"
#include <shape184.hpp>
#include "geometry171.hpp"
#include "order165.hpp"
namespace native76 {
void check(bool a,const char *s){if(!a)throw std::runtime_error(s);}
struct Adaptive86{
    float rate[4]{};
    int width(int n,unsigned *){return 8/n;}
    void update(unsigned,int,int,int){}
};
struct Model {
    bool trace_on=false,ck1=false,grouped86=false,partial86=false,cache93=false;
    int dr_keep_from=-1;
    bool safe=true,core=false,borrowed=false,active=false;
    unsigned completed=0,decode_release=0,started=0,owner=0;
    long profile=0;
    kv83::Pool pool{526336};
    std::vector<int> comp_ids,saved[4];
    int32_t ret[8]={};
    void select94(bool on){assert(on);}
    void init76(int n,bool live){assert(n==4 && live);}
    void finish76(){assert(!core && !borrowed && safe);}
#ifdef OWN_LAB_APPROX276
    // A span request finds a value outside FP16 when its counters are read: at its last span or when it is cancelled.
    int mode276=0;
    bool over276=false;
    unsigned overflow276=0,taken276=0,cleaned276=0;
    std::vector<int> read276;                 // mode of every finished or cancelled pass of spans
    int approx276()const{return mode276;}
    void approx276(int m){assert(m>=0 && m<=31 && safe);mode276=m;over276=false;}
    bool take276(){const bool v=over276;over276=false;taken276+=v;return v;}
    bool pending276()const{return over276;}
    void clean276(){assert(safe && !active && !core && !borrowed);++cleaned276;}
    void count276(){read276.push_back(mode276);if((mode276&30) && overflow276){--overflow276;over276=true;}}
#else
    void count276(){}
#endif
    unsigned aborted=0;
    void cancel184(){assert(safe && active && !borrowed);count276();core=active=false;discard184();clean184();aborted++;}
    void clean184(){assert(!active && !borrowed && !core);profile=0;serve184::current={1,1,65536,false,false};}
    void check184(){assert(active && !core && borrowed && profile==1100);}
    bool lab108(){return true;}
    void discard184(){
#ifdef OWN_LAB_SUFFIX195
        ++drops195;
#endif
        assert(!active && !core && !borrowed && safe);for(int j=0;j<4;j++)pool.release(pool.get(j));}
    int book87(unsigned u,unsigned cap,unsigned mask){assert(safe && !core && !borrowed);return pool.admit(u,cap,mask);}
    void bind76(unsigned u,bool fresh,bool prompt,unsigned q,unsigned in=0,unsigned out=0){
        assert(safe && (!core || (prompt && !u && q==4096)) && (!borrowed || (!prompt && !u && !fresh)));
#ifdef OWN_LAB_SUFFIX195
        ++MockClock195::ticks();
#endif
        if(u!=owner){saved[owner].swap(comp_ids);saved[u].swap(comp_ids);owner=u;}
        auto lease=pool.get(u);assert(lease.limit);
        if(fresh){assert(prompt && lease.limit==in+out+256);comp_ids.clear();}
        safe=false;
    }
    void drain76(){assert(!safe);safe=true;}
    void arm101(long p,bool w){assert(w && safe && !active && matrix165::next(profile,p));profile=p;}
    void arm106(long p,bool w){assert(w && p==profile && !owner);active=true;}
    void snapshot93(long p,const std::string &point){assert(active && safe && p==profile);if(point=="end"){assert(!core && !borrowed);active=false;}}
    void begin98(long p){assert(active && safe && !core && p==profile);core=true;started++;}
    int32_t chunk36(const std::vector<int>& in,const std::vector<int32_t>&,int q,bool){
        assert(!safe && core && q==256 && dr_keep_from==long(in.size())-128);
        auto grid=span171::fixture(profile);
        auto before=comp_ids.size();auto after=before+256*grid.live(grid.cursor(before));
        assert(after<=in.size() && in.size()==unsigned(grid.end()));
        comp_ids.insert(comp_ids.end(),in.begin()+before,in.begin()+after);
        return after==in.size()?23:-1;
    }
    int32_t native170(long p,const std::vector<int>& input,const std::vector<int32_t>&,int32_t f){
        assert(core && safe && f==23 && p==profile);
        auto plan=serve184::active(p);
        assert(plan.aligned==comp_ids.size() && input.size()==plan.tokens);
        while(comp_ids.size()<input.size()){
            auto s=plan.tail(comp_ids.size());comp_ids.insert(comp_ids.end(),input.begin()+s.base,input.begin()+s.end());
        }
        assert(comp_ids==input);count276();return 24;
    }
#ifdef OWN_LAB_WIDE262
    bool poison262=false,coarse262=false,remask262=true;
#ifndef OWN_LAB_CONE235
    bool rule235=false;
#endif
    unsigned closed262=0;
    bool alone276()const{return safe && pool.get(0).limit && !pool.get(0).begin && !pool.get(1).limit && !pool.get(2).limit && !pool.get(3).limit;}
    bool sole262()const{return safe && !owner && pool.get(0).limit && !pool.get(0).begin && !pool.get(1).limit && !pool.get(2).limit && !pool.get(3).limit;}
    void close262(){
        assert(safe && core && active && !borrowed && !owner && profile==serve184::fast);
        const auto &p=serve184::active(profile);
        assert(p.joined && (p.base>=4096 || (!p.base && p.spans==1 && p.aligned>=1280 && p.aligned<4096)) && p.base%256==0 && comp_ids.size()==p.aligned && p.aligned<p.tokens);
        core=active=false;++closed262;count276();clean184();
    }
#endif
    void end98(long p){assert(core && active && safe && p==profile);core=false;completed++;}
    std::vector<float> logits76(){return std::vector<float>(129280,1.f);}
    void borrow95(long p){assert(owner==0 && !core && p==profile && active && !borrowed);borrowed=true;}
    void retire95(long p){assert(borrowed && active && p==profile && safe);borrowed=false;decode_release++;}
    void decode_verify_tp(const int *,int n,int32_t *pred){assert(!safe && !active && n>0 && n<=8);std::fill(pred,pred+n,24);}
    void commit_block(int){assert(!safe);}
#ifdef OWN_LAB_SUFFIX195
#include "test_backend195.inc"
#ifdef OWN_LAB_PARK198
#include "test_backend198.inc"
#ifdef OWN_LAB_ROWS250
#include "test_backend250.inc"
#endif
#endif
#else
    struct Spec{int verified_width,keep[4],predictions[8],bytes,bypass;};
    Spec spec79(int,int,const int*,const std::vector<int32_t>&,int,unsigned*,int*,bool){throw std::runtime_error("unreachable");}
#endif
};
}
#include "live184.hpp"
