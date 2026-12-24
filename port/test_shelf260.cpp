// Real scheduler, the host double of the backend, and the workspace shelf.
#define main unused_main
#include "test_transport184.cpp"
#undef main
#include <random>
int main(){
    std::vector<int32_t> map(129280);for(int i=0;i<129280;i++)map[i]=i;
    Model be;
    Live86 w{524288,{},be,map,123456};
    w.solo57=true;w.boot184();w.enabled195=true;w.first228=128;
    w.total198=40ull<<20;
    w.proof260();
    int rid=100;
    auto slot=[&](unsigned e)->auto&{return w.slots[w.lane184[e]];};
    auto ask=[&](unsigned owner,uint64_t space,const std::vector<int>&in,int cap,int budget=1){
        w.request("W 1 "+std::to_string(owner)+" "+std::to_string(space));
        std::string s="D "+std::to_string(++rid)+" "+std::to_string(cap)+" "+std::to_string(owner)+" "+std::to_string(budget)+" 0 "+std::to_string(in.size());
        for(int v:in)s+=" "+std::to_string(v);
        w.request(s);
        assert(slot(owner).rid==rid);
        const size_t used=slot(owner).used;
        while(slot(owner).rid && slot(owner).anchor<0)w.prefill(w.lane184[owner],true);
        return used;
    };
    auto grow=[](std::vector<int> v,unsigned n,int t){v.insert(v.end(),n,t);return v;};
    std::vector<int> a(9000,5),b(9000,6),c(700,7);
    // One owner, one workspace, alternating conversations.
    assert(ask(0,1,a,524288)==0);
    assert(ask(0,1,b,524288)==0 && w.shelf260.size()==1);
    a=grow(a,40,8);assert(ask(0,1,a,524288)==9000 && w.shelf260.size()==1);
    b=grow(b,40,8);assert(ask(0,1,b,524288)==9000);
    assert(ask(0,1,c,65536)==0 && w.shelf260.size()==2);
    // Reset without a name keeps what was there, stores nothing of its own.
    assert(ask(0,0,std::vector<int>(20,3),65536)==0 && w.shelf260.size()==2);
    // Another workspace never sees it, also on the same owner and same tokens.
    assert(ask(0,2,grow(a,5,8),524288)==0);
    assert(ask(3,2,grow(b,5,8),524288)==0);
    // The original workspace finds both, on other owners as well.
    a=grow(a,7,9);assert(ask(2,1,a,524288)==9040);
    b=grow(b,7,9);assert(ask(1,1,b,524288)==9040);
    // Context class must match. An edited history takes the older branch only if exact.
    assert(ask(2,1,grow(a,5,1),262144)==0);
    auto edited=a;edited[100]=77;assert(ask(2,1,edited,524288)==0);
    a=grow(a,3,2);assert(ask(2,1,a,524288)==9047);
    // Untagged histories are neither kept nor offered.
    assert(ask(0,0,std::vector<int>(9000,11),524288)==0);
    assert(ask(0,1,std::vector<int>(9001,11),524288)==0);
    assert(ask(0,0,std::vector<int>(9002,11),524288)==0);
    // Lane move: a parked sole 512K lease comes back into lane zero and borrows.
    {
        std::vector<int> x(9000,21),y(9000,22);
        ask(0,1,x,524288,300000);w.request("C "+std::to_string(rid));
        ask(1,1,y,524288,300000);w.request("C "+std::to_string(rid));
        assert(w.lane184[0]!=0);
        const auto moves=be.renamed260;
        x=grow(x,300,4);
        assert(ask(0,1,x,524288,300000)==9000);
        assert(be.renamed260==moves+1 && w.lane184[0]==0 && be.borrowed);
        w.request("C "+std::to_string(rid));assert(!be.borrowed);
        y=grow(y,300,4);assert(ask(1,1,y,524288,300000)==9000 && w.lane184[1]==0);
        w.request("C "+std::to_string(rid));
    }
    // Many edited versions of one conversation must not push out a quiet one.
    {
        w.shelf260.clear();w.total198=400000;
        std::vector<int> quiet(9000,51),busy(9000,52);
        ask(0,3,quiet,524288);
        for(int i=0;i<30;i++){busy.push_back(1);busy[8000]=600+i;ask(0,3,busy,524288);}
        assert(ask(0,3,grow(quiet,5,2),524288)==9000);
    }
    w.total198=1000000;
    // Random traffic against a reference. Reuse is always an exact own prefix.
    std::mt19937 rng(260);
    struct Conv{uint64_t space;int cap;std::vector<int> t;};
    std::vector<Conv> convs;
    size_t hits=0,misses=0;
    for(int step=0;step<1500;step++){
        if(convs.size()<14 && (convs.empty() || rng()%6==0)){
            Conv v{1+rng()%3,(rng()%3)?524288:262144,{}};
            v.t.assign(4100+rng()%9000,30+int(rng()%4));v.t.push_back(1000+step);convs.push_back(v);
        }
        auto &v=convs[rng()%convs.size()];
        if(rng()%9==0)v.t[rng()%v.t.size()]=int(2000+rng()%50);   // edit
        v.t=grow(v.t,1+rng()%300,int(40+rng()%4));
        if(v.t.size()>60000)v.t.resize(5000);
        const unsigned owner=rng()%4;
        const auto used=ask(owner,v.space,v.t,v.cap,rng()%4==0?(v.cap==524288?300000:500):1);
        (used?hits:misses)++;
        const auto &s=slot(owner);
        assert(s.held==v.t && be.view(w.lane184[owner])==v.t);
        if(s.rid)w.request("C "+std::to_string(rid));
        size_t bytes=0;
        for(const auto &e:w.shelf260){assert(e.space && e.held==e.host.copy);bytes+=e.host.size198();}
        for(const auto &e:w.slots){if(e.host198){bytes+=e.host198.size198();assert(e.host198.copy==e.held);}}
        assert(bytes<=w.total198+4*60000);        // a record being brought back is held by the caller, the real pool counts it
        unsigned mask=0;for(int l:w.lane184)mask|=1u<<l;
        assert(mask==15);
    }
    assert(hits>600 && misses>50 && be.renamed260>50);
    std::printf("shelf260 PASS hits=%zu misses=%zu moves=%u\n",hits,misses,be.renamed260);
}
