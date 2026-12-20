#include "shape184.hpp"
#include "geometry171.hpp"
#include "plan178.hpp"
#define OWN_LAB_MATRIX165 1
#include "order165.hpp"
#include "cone164_plan.inc"
#include "band166_plan.inc"
#include "owner176.hpp"
#include <cassert>
#include <cstdio>
int main(){
    using namespace serve184;
    for(unsigned n:proofs186){
        const Shape s(n,1,131072,true,true);
        select(s);
        for(long rid:{1070L,1080L}){
            const auto idx=sample186(rid);
            assert(idx<s.spans && s.block(idx)+16==((s.spans>2)?48u:s.aligned/256));
            assert(Plan164::old(rid,s.spans)==(rid==1080?s.spans-1:0u));
            assert(Plan164::prior(rid,s.spans,s.spans)==(rid==1080?18*(s.spans-1):0u));
            const unsigned b=s.aligned/256;
            owner176::Counts checks{};
            for(unsigned i=0;i<2;++i)checks.before[i]=checks.compared[i]=b;
            if(rid==1080)checks.route=checks.left=checks.right=b;
            const unsigned route=rid==1080?b:0u;
            checks.end(route,b,route,b);
            bool bad=false;
            try{checks.end(route,b,route,b+1);}catch(const std::logic_error&){bad=true;}
            assert(bad);
        }
    }
    for(unsigned n=4096;n<=8192;n+=256){
        const unsigned blocks=n/256,lead=blocks-16;
        unsigned fills=0,long20=0;
        for(unsigned j=0;j<16;++j){
            if((lead+j+1)*256<=512)++fills;
            else ++long20;
        }
        assert(fills186(blocks)==fills && 16-fills==long20);
        for(unsigned l:{24u,28u,32u,36u})assert(Band166::start(l)>=2);
    }
    for(unsigned r=0;r<=255;++r){
        int frame[256];
        for(int i=0;i<256;++i)frame[i]=i-256;
        for(unsigned j=0;j<r;++j)frame[j%128]=int(j);
        auto q=features186(r);
        assert(q.end()<=256 && q.count<=128);
        for(unsigned j=0;j<128;++j)
            assert(frame[j<q.count?q.base+j:j-q.count]==int(r+j)-128);
    }
    select(Shape(4608,1,131072,true,true));
    bool wrong=false;
    try{(void)active(1070);}catch(const std::runtime_error&){wrong=true;}
    assert(wrong);
    select(Shape(4096,1,131072,true,true));
    booted=true;wrong=false;
    try{(void)active(1080);}catch(const std::runtime_error&){wrong=true;}
    assert(wrong && active(fast).spans==1);
    // Both phases have 14 carriers but exactly one same-visit peer
    // rewrite. Missing ready must fail even without timing noise.
    for(unsigned rank=0;rank<8;++rank){
        x2_178::ExtraOB ob;
        constexpr unsigned span=256*5120,base=4096;
        auto reject=[](auto f){bool bad=false;try{f();}catch(const std::runtime_error&){bad=true;}assert(bad);};
        for(int old=0;old<14;++old){
            ob.receive(base,42,old);
            assert(!ob.conflicts(base+span,16,43));
            reject([&]{ob.receive(base,42,old);});
            reject([&]{ob.conflicts(base+rank*640,640,43);});
            if(old==13){
                reject([&]{ob.end(old);});
                reject([&]{ob.conflicts(base,span,44);});
                assert(ob.conflicts(base,span,43));ob.ready();
                reject([&]{ob.conflicts(base,span,43);});
                reject([&]{ob.ready();});
            }else reject([&]{ob.conflicts(base,span,43);});
            ob.end(old);
        }
        ob.verify(1);
    }
    unsigned included=0,steps=0;
    for(unsigned n=1;n<=cap183::short_prompt;++n){
        Shape a(n,1024,cap183::lease,true,true),b(n,1024,cap183::lease,false,true),d(n,1024,cap183::lease,true,false);
        assert(!b.spans && !d.spans);
        if(n<4096){assert(!a.spans);continue;}
        ++included;
        assert(a.aligned%256==0 && a.aligned<=n && n-a.aligned<256);
        span171::Geometry grid(a.aligned/256);
        assert(a.spans==unsigned(grid.spans) && unsigned(grid.k)==a.first());
        assert(a.offset()==unsigned(a.first()<16));
        for(unsigned i=0;i<a.spans;++i){
            assert(unsigned(grid.before(i))==a.block(i));
            if(i>=a.offset()){
                assert(grid.live(i)==16);
                assert(i-a.offset()<a.full());
            }
        }
        for(unsigned v=a.aligned;v<n;){
            auto s=a.tail(v);
            assert(s.base==v && s.count && s.count<=128 && s.end()<=n);
            ++steps;v=s.end();
        }
    }
    for(unsigned n=1;n<524288;++n){
        unsigned amount=n<cap183::lease ? cap183::lease-n : 1;
        const bool ok=n>=4096 && n<=cap183::short_prompt;
        assert(physical185(524288,n,amount,true)==(ok?cap183::lease:524288u));
        assert(physical185(524288,n,amount+1,true)==524288);
        assert(physical185(524288,n,1,false)==524288);
        assert(physical185(524288,n,~0u,true)==524288);
        assert(physical185(262144,n,1,true)==262144);
        assert(fits185(cap183::lease,n,amount)==(n<cap183::lease));
        assert(!fits185(cap183::lease,n,amount+1));
    }
    assert(!fits185(cap183::lease,~0u,1) && !fits185(cap183::lease,0,1));
    for(int width:{2,4,6,8})for(long room=2;room<=32;++room){
        auto verify=bounded185(width,long(cap183::lease)-room);
        assert(verify>=2 && !(verify%2) && verify<=width && verify<=room);
        assert(verify==width || (verify+2>room && verify<width));
    }
    for(long p:{-1L,long(cap183::lease)-1,long(cap183::lease)}) {
        bool bad=false;
        try{(void)bounded185(4,p);}catch(const std::invalid_argument&){bad=true;}
        assert(bad);
    }
    assert(bool(Shape(262145,10,524288,true,true).aligned)==cap183::long_enabled);
    if constexpr(cap183::long_enabled){
        for(unsigned n=1;n<cap183::whole;++n){
            Shape a(n,cap183::whole-n,cap183::whole,true,true);
            assert(!Shape(n,1,cap183::whole,true,false).spans);
            assert(!Shape(n,1,cap183::whole,false,true).spans);
            if(n<4096){assert(!a.spans);continue;}
            assert(a.aligned==n/256*256 && a.spans<=128);
            span171::Geometry grid(a.aligned/256);
            assert(a.spans==unsigned(grid.spans) && unsigned(grid.k)==a.first());
            assert(!a.block(0) && a.block(a.spans-1)+16==a.aligned/256);
            for(unsigned k=a.aligned;k<n;){
                auto t=a.tail(k);
                assert(t.base==k && t.count<=128 && t.count && t.end()<=n);
                k=t.end();
            }
        }
        for(int w:{2,4,6,8})for(long room=2;room<=32;++room){
            auto m=bounded185(w,long(cap183::whole)-room,cap183::whole);
            assert(m>=2 && !(m%2) && m<=w && m<=room);
        }
    }
    for(auto invalid:{0u,65536u,262144u,~0u}) {
        bool bad=false;
        try{Shape s(invalid,1,65536,true,true);(void)s;}
        catch(const std::invalid_argument&){bad=true;}
        assert(bad);
    }
    std::printf("184 planned %u endpoints and %u slices checked\n",included,steps);
}
