#include "suffix195.hpp"
#include "kv83.hpp"
#include <cstdlib>
#include <cassert>
#include <algorithm>
#include <iostream>
using namespace suffix195;
#ifdef OWN_LAB_SPLIT260
static constexpr size_t top=ceiling260;
#elif defined(OWN_LAB_SHARE261)
static constexpr size_t top=cap183::prompt;
#else
static constexpr size_t top=ceiling218;
#endif
static unsigned run(size_t a,size_t b,unsigned cap,bool one) {
    Plan p=plan(a,b,cap,one);
    if(!p) return 0;
    assert(one && a>=floor && b>a && b-a>=minimum && b<cap && b<=cap183::prompt);
    assert(p.begin%quantum==0 && p.end%128==0 && p.begin>=a && p.begin-a<quantum);
    assert(p.end<b && b-p.end<=128 && p.end-p.begin>=extent);
    assert(!p.contains(p.begin-1) && !p.contains(p.end));
    unsigned visits=0;
    for(size_t at=a;at<b;){
        if(p.contains(at)){
            assert(at%128==0 && at+128<b);
            const auto rows=width(at,b);
            assert(rows==block || (rows==256 && at%256==0 && at+rows<=top));
            assert(at+rows<b && at+rows<=p.end);
            at+=rows; ++visits;
        }else{
            assert(at<p.begin || at>=p.end);
            at+=std::min<size_t>({8,b-at,256-at%256,p.begin>at?p.begin-at:b-at});
        }
    }
    assert(visits==p.visits());
    return visits;
}
#ifdef OWN_LAB_SMALL228
static void test228(){
    static_assert(plan228(0,257,65536,true,128).visits()==1);
    static_assert(!plan228(0,256,65536,true,128));
    static_assert(!plan228(0,4096,65536,true,128));
    static_assert(!plan228(1,1281,65536,true,0));
    static_assert(!plan228(1,1281,65536,true,1024));
    static_assert(!plan228(1024,1280,65536,true,128));
    static_assert(!plan228(0,1281,1281,true,128));
    static_assert(!plan228(0,1281,65536,false,128));
    static_assert(!plan228(0,1280,65536,true,1152));
    static_assert(!plan228(1,~size_t(0),65536,true,128));
    static_assert(!plan228(~size_t(0),513,65536,true,128));
    static_assert(plan228(0,1281,65536,true,1152).visits()==1);
    static_assert(plan228(1024,1281,65536,true,128).begin==1152);
    static_assert(plan228(0,1153,65536,true,128).end==1024);
    static_assert(plan228(0,1629,65536,true,128).visits()==6);
    static_assert(!plan228(0,1629,65536,true,128).contains(1024));
    unsigned pairs=0,seen=0;
#ifdef OWN_LAB_SHARE261
    static_assert(plan228(0,130,65536,true,zero261).visits()==1 && plan228(0,130,65536,true,zero261).contains(0));
    static_assert(!plan228(0,128,65536,true,zero261) && !plan228(0,129,65536,false,zero261));
    static_assert(plan228(0,897,65536,true,zero261).visits()==4 && plan228(0,2305,65536,true,zero261).begin==0);
    static_assert(!plan228(0,4096,65536,true,zero261) && plan228(5,300,65536,true,zero261).begin==128);
    const unsigned firsts[]={zero261,128u,1152u};
#else
    const unsigned firsts[]={128u,1152u};
#endif
    for(unsigned grid:firsts)for(unsigned n=1;n<=4353;++n) {
        for(unsigned held:{0u,1u,7u,127u,128u,129u,383u,513u,895u,896u,897u,
                           1023u,1024u,1025u,1151u,1152u,1153u,3968u,4095u,4096u,n-1}){
            const unsigned first=grid==1?0:grid;
            const auto v=plan228(held,n,65536,true,grid);
            ++pairs;
            bool exists=false;
            if(held<floor && (held || n<floor))
                for(unsigned i=first;i+128<n;i+=128)
                    exists|=i>=held && i!=1024;
            assert(bool(v)==exists);
            if(!exists)continue;
            unsigned visits=0;
            assert(v.begin>=first && v.begin>=held && v.end<n && v.end<=n-1);
            for(unsigned at=held;at<n;) {
                if(v.contains(at)){
                    auto rows=width(at,n);
                    assert(at%rows==0 && at+rows<=v.end && (at>=1152 || at+rows<=1024));
                    at+=rows;++visits;
                }else{
                    const unsigned k=std::min({8u,n-at,256-at%256,at<v.begin?v.begin-at:n-at});
                    assert(k && (at<v.begin || at>=v.end || (at>=1024 && at+k<=1152)));
                    at+=k;
                }
            }
            assert(visits && visits==v.visits());
        }
    }
    for(int a=0;a<4096;a+=128)for(int m:{128,256})for(int slot=0;slot<8;++slot){
        const int si=std::min(3,slot);
        long lengths[256]{};int direct=0;
        for(int i=0;i<m;++i){
            lengths[i]=(a+i+1)/(si==3?1:2);
            direct+=lengths[i]<=512;
        }
#ifdef OWN_LAB_SHARE261
        const bool ok=a!=1024 && a%m==0;
#else
        const bool ok=a && a!=1024 && a%m==0;
#endif
        assert(index228(a,m,si,slot,direct,m-direct,lengths)==ok);
        assert(!index228(a,m,(si+1)%4,slot,direct,m-direct,lengths));
        assert(!index228(a,m,si,slot,m-direct,direct,lengths));
        assert(!index228(a,m,si,slot,1,m-1,lengths));
        assert(!index228(a,m,si,slot,direct,m-direct,nullptr));
        ++lengths[m/2];
        assert(!index228(a,m,si,slot,direct,m-direct,lengths));
        ++seen;
    }
#if defined(OWN_LAB_SHORT276) && defined(OWN_LAB_RAGGED245)
    // Partial tiles behind the first ring: every grid point but 1024, whole
    // groups of eight, and never a mix of direct and scored rows.
    for(unsigned a=0;a<4096;a+=8)for(unsigned n=a+1;n<=a+140;++n){
        const unsigned rows=ragged245(a,n,65536);
        const bool want=a>=128 && a%128==0 && a!=1024 && n-a>96 && n-a<=128;
        assert(bool(rows)==want);
        if(!want)continue;
        assert(rows%8==0 && rows>=96 && a+rows<n && n-a-rows<=8);
        for(int slot=0;slot<8;++slot){
            const int si=std::min(3,slot);
            long lengths[128]{};int direct=0;
            for(unsigned i=0;i<rows;++i){lengths[i]=(a+i+1)/(si==3?1:2);direct+=lengths[i]<=512;}
            assert(index228(a,int(rows),si,slot,direct,int(rows)-direct,lengths));
            assert(!index228(a+8,int(rows),si,slot,direct,int(rows)-direct,lengths) && !index228(a,int(rows)-1,si,slot,direct,int(rows)-1-direct,lengths));
        }
    }
#endif
    std::cout<<"228 short plans "<<pairs<<" index sets "<<seen<<" OK\n";
}
#endif
int main(){
#ifdef OWN_LAB_SMALL228
    test228();
#endif
    size_t probes=0,visits=0;
#ifdef OWN_LAB_SUFFIX218
    static_assert(width(4096,4352)==128 && width(4096,4353)==256);
    static_assert(width(4224,4600)==128);
#ifdef OWN_LAB_SPLIT260
    // Above the old ceiling: two 128-row halves in one 256-row tile, up to the new one.
    static_assert(width(ceiling218,ceiling218+512)==256 && split260(ceiling218) && !split260(ceiling218-256));
    static_assert(split260(4352,true) && !split260(4224,true));
    static_assert(width(ceiling260-256,ceiling260+512)==256 && width(ceiling260,ceiling260+512)==128);
    static_assert(!split260(ceiling260) && !split260(ceiling260,true));
#elif defined(OWN_LAB_SHARE261)
    // Every aligned position up to the end of the longest prompt.
    static_assert(width(ceiling218,ceiling218+512)==256 && width(cap183::prompt-512,cap183::prompt)==256);
    static_assert(width(cap183::prompt-256,cap183::prompt)==128 && !large218(cap183::prompt));
#else
    static_assert(width(ceiling218,ceiling218+512)==128);
#endif
    static_assert(width(ceiling218-256,ceiling218+128)==256);
    static_assert(!large218(~size_t(0)));
#ifdef OWN_LAB_TILE220
    static_assert(plan(4097,5637,65536,true).begin==4224);
    static_assert(plan(4096,4225,65536,true).visits()==1);
    static_assert(plan(4096,4224,65536,true).visits()==0);
    static_assert(plan(4097,4226,65536,true).visits()==0);
    static_assert(plan(ceiling218,ceiling218+129,524288,true).visits()==1);
    static_assert(plan(4096,4353,65536,true).visits()==1);
    static_assert(plan(4097,4353,65536,true).visits()==1);
#endif
#ifdef OWN_LAB_SPLIT260
    assert(run(ceiling218-512,ceiling218+513,524288,true)==4);
    assert(run(ceiling260-512,ceiling260+513,524288,true)==6);
#elif defined(OWN_LAB_SHARE261)
    assert(run(ceiling218-512,ceiling218+513,524288,true)==4);
    assert(run(cap183::prompt-1024,cap183::prompt-1,524288,true)==4);
#else
    assert(run(ceiling218-512,ceiling218+513,524288,true)==6);
#endif
    assert(run(ceiling218-513,ceiling218+128,524288,true)==2);
#endif
    for(unsigned cap:{65536u,131072u,262144u,cap183::lease,524288u}) {
        for(size_t x:{0u,3840u,4096u,16384u,cap-512u,cap183::prompt-512u,cap183::prompt}){
            for(unsigned s=0;s<256;++s)for(unsigned n:{0u,1u,7u,8u,127u,128u,129u,130u,212u,213u,254u,255u,256u,257u,510u,511u,512u,513u,640u,895u,896u,1024u,3070u,3903u,4096u,16384u}){
                assert(!plan(x+s,x+s+n,cap,false));
                assert(!plan(x+s+n,x+s,cap,true));
                auto k=run(x+s,x+s+n,cap,true);
#ifdef OWN_LAB_TILE220
                const auto pad=(128-(x+s)%128)%128;
                assert(bool(k)==(x+s>=floor && n>=pad+129 && x+s+n<=cap183::prompt && x+s+n<cap));
#else
                if(x+s>=floor && n>=minimum && x+s+n<=cap183::prompt && x+s+n<cap)assert(k>=(large218((x+s+255)/256*256)?1u:2u));
#endif
                visits+=k;++probes;
            }
        }
        visits+=run(4097,cap183::prompt,cap,true);
    }
    assert(!plan(0,cap183::prompt,524288,true));
    assert(!plan(4096,~size_t(0),524288,true));
    assert(!plan(~size_t(0),4096,524288,true));
    assert(plan(4096,4610,65536,true).contains(4096));
    assert(!plan(4096,4610,65536,true).contains(4097));
    std::cout<<"195 boundaries "<<probes<<" native chunks "<<visits<<" OK\n";
}
