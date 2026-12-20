#include "test_live_model.hpp"
using namespace native76;
int main(){
    (void)&native76::live86;
    std::vector<int32_t> map(129280);for(int i=0;i<129280;i++)map[i]=i;
    Model be;
    Live86 w{524288,{},be,map,123456};
    w.solo57=true;
    w.boot184();
    constexpr unsigned primes=2*std::size(serve184::proofs186);
    assert(be.started==primes && be.completed==primes && !be.active);
    bool duplicate=false;try{w.boot184();}catch(const std::runtime_error&){duplicate=true;}
    assert(duplicate && be.started==primes);
    auto request=[&](int rid,int lane,unsigned count,unsigned budget=8,unsigned cap=131072,int token=5){
        std::string s="D "+std::to_string(rid)+" "+std::to_string(cap)+" "+std::to_string(lane)+" "+std::to_string(budget)+" 0 "+std::to_string(count);
        for(unsigned j=0;j<count;j++)s+=" "+std::to_string(token);
        w.request(s);
    };
    auto drive=[&](int u,bool alone){
        auto &slot=w.slots[w.lane184[u]];
        assert(slot.rid);
        while(slot.rid && slot.anchor<0)w.prefill(w.lane184[u],alone);
    };
#ifdef OWN_LAB_PARK198
    {
#include "test_scheduler198.inc"
    }
#endif
    request(1070,3,8357);
    assert(w.slots[0].rid==1070 && be.profile==1100);
    w.prefill(0,true);
    request(1080,1,16);request(1090,2,16);
    assert(w.deferred184.size()==2);
    w.request("C 1090");assert(w.deferred184.size()==1);
    drive(3,true);assert(be.borrowed);
    w.receive(false);
    assert(w.deferred184.empty() && !be.borrowed && !be.active && w.slots[1].rid==1080);
    drive(1,false);
    w.request("C 1070");w.request("C 1080");
    request(9,1,17,1);
    assert(w.slots[1].used==16);
    drive(1,true);
    request(10,2,9000,2,131072,6);
    w.prefill(0,true);w.request("C 10");assert(!w.slots[0].rid);
    assert(!be.active && w.slots[0].held.empty());
    request(11,2,9001,1);w.request("C 11");assert(!be.active && w.slots[0].held.empty());
    request(11,2,131071,1);drive(2,true);
    request(12,2,131072,1);
    assert(!w.slots[0].rid);
    request(13,0,262143,1,262144,8);drive(0,true);
    request(14,2,4,10,262144);
    request(15,0,5,10,131072);
    request(16,3,6,10,65536);
    request(17,1,7,10,65536);
    for(int u=0;u<4;u++)drive(u,false);
    for(int rid=14;rid<=17;rid++)w.request("C "+std::to_string(rid));
    w.request("S 1080 131072 0 1 0 1 1");
    assert(be.completed==primes+3 && be.started==primes+4 && be.decode_release==3 && be.aborted==2 && !be.active);
    // No new public alias. Growth must always replace the physical lease.
    request(18,3,262144,1024,cap183::lease);
    assert(!w.slots[w.lane184[3]].rid);
    request(19,3,262144,1024,524288,11);
    assert(w.slots[0].cap==int(cap183::lease) && w.slots[0].wide98 && w.slots[0].client185==524288);
    assert(be.pool.get(0).limit==cap183::lease+kv83::Pool::page);
    drive(3,true);assert(be.borrowed);
    request(20,1,16,5,65536);
    assert(w.slots[0].rid==19 && !w.slots[w.lane184[1]].rid && be.borrowed);
    w.request("C 19");
    assert(!be.borrowed && !be.active);
    request(21,3,262145,1023,524288,11);
    assert(w.slots[0].used==262144 && !w.slots[0].wide98 && w.slots[0].cap==int(cap183::lease));
    drive(3,true);w.request("C 21");
    request(22,3,262146,1023,524288,11);
    assert(!w.slots[0].used && w.slots[0].wide98==cap183::long_enabled && w.slots[0].cap==524288);
    assert(be.pool.get(0).limit==524288+kv83::Pool::page);
    w.request("C 22");
    request(23,0,16,8,65536);
    request(24,2,16384,4096,524288);
    assert(!w.slots[w.lane184[2]].rid);
    w.request("C 23");
    request(25,1,262144,1025,524288);
    assert(w.slots[w.lane184[1]].wide98==cap183::long_enabled && w.slots[w.lane184[1]].cap==524288);
    w.request("C 25");
#ifdef OWN_LAB_LONG215
    int probe215=800;
    for(unsigned n:{197633u,262145u,266241u,419430u,458752u,523264u,524033u,524287u}){
        const unsigned out=std::min(65536u,524288-n);
        const int rid=++probe215;
        request(rid,2,n,out,524288,rid);
        assert(w.slots[0].wide98 && !w.slots[0].used && w.slots[0].cap==524288);
        assert(be.pool.get(0).limit==524288+kv83::Pool::page);
        drive(2,true);
        if(out==1){
            assert(!be.borrowed && !be.active && !w.slots[0].rid && w.slots[0].held.size()==n);
            continue;
        }
        assert(be.borrowed && be.comp_ids.size()==n && w.slots[0].anchor>=0);
        w.request("C "+std::to_string(rid));
        assert(!be.active && !be.borrowed);
        if(n+512<524288){
            request(++probe215,2,n+512,1,524288,rid);
            auto &slot=w.slots[w.lane184[2]];
            assert(!slot.wide98 && slot.used==n && slot.cap==524288);
            w.request("C "+std::to_string(probe215));
        }
    }
    std::fprintf(stderr,"215 long cold, cancellation, extension, boundary and 64K reserve PASS\n");
#endif
    // Exercise every residual tile count around the new cutoff, all
    // context aliases, exact extensions and normal cooperative admission.
    int n186=2000;
    for(unsigned cap:{65536u,131072u,262144u,524288u}) {
        for(unsigned n:{4095u,4096u,4097u,4224u,4225u,4351u,4352u,7688u,8191u,8192u}){
            int rid=++n186;
            request(rid,2,n,4,cap,7+rid);
            auto &s=w.slots[w.lane184[2]];
            assert(s.rid==rid && s.wide98==(n>=4096) && !s.used);
            assert(s.cap==int(n>=4096 && cap==524288 ? cap183::lease : cap));
            if(n>=4096){
                drive(2,true);
                assert(be.borrowed && be.comp_ids.size()==n && s.anchor>=0);
                w.request("C "+std::to_string(rid));
                assert(!be.active && !be.borrowed);
                request(++n186,2,n+1,4,cap,7+rid);
                auto &e=w.slots[w.lane184[2]];
                assert(e.rid==n186 && !e.wide98 && e.used==n);
            }
            w.request("C "+std::to_string(n186));
        }
    }
    for(unsigned k=0;k<16;k++){
        const unsigned n=4096+k*256;
        const int rid=++n186;
        request(rid,0,n,3,65536,rid);
        assert(w.slots[0].wide98);
        drive(0,true);
        assert(be.borrowed && be.comp_ids.size()==n);
        w.request("C "+std::to_string(rid));
    }
    request(3010,0,16,8,65536);
    request(3011,1,4096,8,65536);
    assert(!w.slots[w.lane184[1]].wide98 && w.slots[w.lane184[1]].rid==3011);
    w.request("C 3010");w.request("C 3011");
#ifdef OWN_LAB_SUFFIX195
#include "test_scheduler195.inc"
#endif
    std::fprintf(stderr,"186 single span, leading tiles, continued and mixed slots OK\n");
    std::fprintf(stderr,"185 physical cap, overflow, continued growth and isolation OK\n");
    std::fprintf(stderr,"184 transport: short, long, suffixes, remap, guards, self-test, reuse, cancellation, contention, 4 tenants OK\n");
}
