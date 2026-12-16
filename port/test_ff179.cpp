// CPU test of the actual 179 handoff. Distinct OB slices, stream and pre
// pointers, slot-local mix planes and seven destinations on every rank.
#include "plan179.hpp"
#include "plan178.hpp"
#include <chrono>
#include <thread>
#include "x1_plan173.hpp"
#include <cassert>
#include <algorithm>
#include <vector>
#include <cstdio>
#include <cstdint>
#include <memory>
#include <cstring>
#include <string>

constexpr int TILES=8;
using act_t=float;
#define OWN_LAB_FF179
struct Act{};
namespace ops41sycl {
template<class T> struct HcPostPrePM{int h;unsigned m;size_t ss,xs,ps,cs,pss,pds,mxs,os;};
template<class T> struct HcPostPM{int h;unsigned m;size_t ss,xs,ps,cs,pss,pds;};
}
struct ze_copy_region_t{unsigned x,y,z,w,h,d;};
namespace tp8 {struct XchgP8{unsigned off,rows,lo,hi,stride,seq;bool protect=false;};}
struct Host{
    static constexpr unsigned xobM=64,xactM=xobM+256*5120,base146=xactM+256*7*2304,plane146=6144;
    unsigned span120=0;
    int mt_n=256;
    bool active36=true,skip_head=true,mt_heads=false,mt_small=true,check110=false;
    bool use115=true;
    long request115=1040;
    int td0[8]{},td1[8]{};
    unsigned xseq[8]{};
    bool both119() const{return true;}
    bool selected119(bool) const{return range36.slot<15;}
    unsigned index119(bool x4)const{return 2*unsigned(range36.slot+15*ord)+unsigned(x4);}
    int ord=0;
    struct{int pass=2,begin=3,end=4,slot=0;}range36;
    struct{bool pipe48=true,pipe49=true,resident60=true,q4_hash37=false,head=true;int layer_end=40,q4_span46=16;}o;
    struct{int h=5120,mid=2304;}g;
    struct{int limit=1;}span98;
    struct Scratch{float *pre_f,*post_f,*comb_f,*x,*cur_pre,*act,*ob,*shg,*shu;};
    struct{uint64_t bytes=0;unsigned begin=0,end=0,last=0;}xp8[8];
    struct{unsigned issued49=0;}stats[8];
    struct{unsigned post[2]{},armed=0;}ow146[8];
    struct{bool armed=false,x4=false,launched=false;float*shared_x=nullptr;struct{bool raw=true;}next;}pipe48[8];
    struct{int copy=0;unsigned joined=0,issued=0;bool x4=false;tp8::XchgP8 op{};}copy115[8];
    struct{bool bound=true; struct{float*xn;}slots[16];}un37[8];
    struct{float *p[8][8];}direct;
    struct{float *stream,*mix;}carry36[8][15];
    struct{bool is_in_order()const{return true;}
           auto &memcpy(void*d,const void*s,size_t n){std::memcpy(d,s,n);return *this;}
           void wait_and_throw(){}}qs[8];
    std::vector<float> memory[8];
    float *strm[8]{},*xarena[8]{};
    float stream[8][16]{},pre[8][16]{},xn[8][16]{},unused[8]{};
    bool active146()const{return true;}
    bool owned146(bool)const{return true;}
    unsigned off146(bool)const{return base146+(range36.slot+1)*plane146;}
    unsigned spans120()const{return 4;}
    bool post_pre_ok()const{return true;}
    void shared_pair56(int c,const std::string &p,float*ptr,float*,float*){
        assert(p=="blk."+std::to_string(range36.begin)+".");
        assert(ptr==&xn[c][range36.slot+1]);
    }
    void check115(bool ok,const char*){assert(ok);}
    bool zeCommandListAppendMemoryCopyRegion(int c,float*dst,const ze_copy_region_t *d,unsigned dp,unsigned ds,
          const float*src,const ze_copy_region_t*s,unsigned sp,unsigned ss,void*,int,void*){
        assert(dp==4*5120 && sp==dp && ds==256*dp && ss==ds);
        assert(s==d && d->w==4*640 && d->h==256 && d->d==1 && !d->x && !d->y && !d->z);
        assert(src==xarena[c]+xobM+640*c);
        int target=-1;
        for(int j=0;j<8;++j)if(dst==xarena[j]+xobM+640*c)target=j;
        assert(target!=-1 && target!=c);
        for(unsigned r:{0u,37u,255u})for(unsigned i:{0u,347u,639u})dst[5120*r+i]=src[5120*r+i];
        return true;
    }
    void validate(int c,float *s,const float *ob,const float *post,const float *comb,const float *m,float *p){
        int slot=range36.slot-1;
        assert(s==&stream[c][slot] && p==&pre[c][slot]);
        assert(m==xarena[c]+base146+(slot+1)*plane146 && post==m+1024 && comb==m+2048);
        assert(ob==xarena[c]+xobM);
        for(unsigned r:{0u,37u,255u})for(unsigned i:{0u,347u,639u})for(unsigned k=0;k<8;++k)
            assert(ob[r*5120+k*640+i]==float(100000*slot+10000*k+r+2*i));
        *s+=1;*p+=1;
    }
    void hcpp_launch(int c,ops41sycl::HcPostPrePM<Act> k,float*s,const float*ob,
         const float*post,const float*comb,const float*m,float*p,const float*b,float *x){
        assert(x==&unused[c] && b==m && k.h==5120 && k.m==256 && range36.begin!=13);
        validate(c,s,ob,post,comb,m,p);
    }
    void launch(int c,unsigned n,int local,ops41sycl::HcPostPM<Act> k,float*s,const float*ob,
         const float*post,const float*comb,const float*m,float*p){
        assert(k.h==5120 && k.m==256 && n==256*5120 && local==64 && range36.begin==13);
        validate(c,s,ob,post,comb,m,p);
    }
    bool mx_ready[8]{};
#include "ff179.inc"
    void run(long requested){
        request115=requested;
        Scratch b[8]{};
        for(int c=0;c<8;++c){
            memory[c].resize(base146+plane146*18);
            xarena[c]=memory[c].data();
            td0[c]=640*c;td1[c]=640*(c+1);
            copy115[c].copy=c;
            b[c].ob=xarena[c]+xobM;b[c].act=xarena[c]+xactM;b[c].x=&unused[c];
            for(int i=0;i<16;++i)un37[c].slots[i].xn=&xn[c][i];
        }
        for(int c=0;c<8;++c)for(int j=0;j<8;++j)direct.p[c][j]=xarena[j];
        for(span120=0;span120<4;++span120)for(int l=3;l<=19;++l)if(ff179::resident(l)){
            for(int j=0;j<16;++j){
                range36={2,l,l+1,j};
                for(int c=0;c<8;++c){
                    auto &q=copy115[c];
                    strm[c]=&stream[c][j];
                    b[c].cur_pre=&pre[c][j];
                    for(int t=1;t<16;++t)carry36[c][t-1]={&stream[c][t==j?0:t],&pre[c][t==j?0:t]};
                    enter179(c,l,b[c],xarena[c]+off146(true));
                    if(j==15)continue;
                    assert(q.issued+out179[c].skipped==index119(false));
                    bool protect=j!=0;
                    pipe48[c].armed=true;
                    if(j && j<15 && c==0) {
                        bool failed=false;
                        try{prior179(c,xactM,2304,1791,protect);}
                        catch(const std::runtime_error &){failed=true;}
                        assert(failed && protect);
                    }
                    prior179(c,xactM,2304,1792,protect);
                    assert(!protect);
                    xp8[c].begin=xactM;xp8[c].end=xactM+1792u*2304;xp8[c].last=xseq[c]+1;
                    q.op={xactM,1792,unsigned(288*c),unsigned(288*(c+1)),2304,++xseq[c]};
                    q.x4=false;
                    pipe48[c].launched=true;
                    pipe48[c].shared_x=nullptr;
                    pipe48[c].armed=true;
                    if(j)for(int d=1;d<8;++d)region179(c,(c+d)%8,q.op);
                    ++q.issued;
                    // X3 disarms on return from xsite, before lookahead.
                    if(j==0 && c==0 && early179()){
                        bool rejected=false;
                        try{advance179(c,b[c],"blk."+std::to_string(l)+".");}
                        catch(const std::runtime_error &){rejected=true;}
                        assert(rejected);
                    }
                    pipe48[c].armed=false;
                    if(j<14 && early179())advance179(c,b[c],"blk."+std::to_string(l)+".");
                    ++q.joined;
                }
                for(int c=0;c<8;++c){
                    if(j>0 && j<15)drain179(c,l,b[c]);
                    pipe48[c].launched=false;
                    for(unsigned r:{0u,37u,255u})for(unsigned i:{0u,347u,639u})
                        b[c].ob[r*5120+640*c+i]=float(j*100000+10000*c+r+2*i);
                    if(j<14){
                        pipe48[c].armed=pipe48[c].x4=true;
                        delay179(c,l,b[c],xarena[c]+off146(true),"blk."+std::to_string(l)+".");
                    }else{
                        if(j==14){
                            auto &old=out179[c].ob;
                            assert(old.conflicts(xobM,256*5120,++xseq[c]));
                            old.ready();old.end(j-1);
                            copy115[c].x4=true;
                            ++copy115[c].issued;++copy115[c].joined;
                        }
                        out179[c].t.finish(j);
                    }
                }
                mt_n=0;
                if(j<14) {
                    --xp8[7].last;
                    bool failed=false;
                    try{retire179();}catch(const std::runtime_error&){failed=true;}
                    assert(failed);
                    for(auto &v:out179)assert(!v.retired);
                    ++xp8[7].last;
                }
                retire179();
                mt_n=256;
            }
            ++ord;
        }
        for(int c=0;c<8;++c){
            assert(out179[c].skipped==840 && xp8[c].bytes==uint64_t(840)*7*640*256*4);
            assert(copy115[c].issued==960 && copy115[c].joined==960);
            for(int i=0;i<16;++i)assert(stream[c][i]==(i<14?60:0) && stream[c][i]==pre[c][i]);
        }
        finish179();
    }
};
int main(){
    for(long r:{1040,1050})std::make_unique<Host>()->run(r);
    std::printf("179 CPU handoffs=13440 regions=94080\n");
}
