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
#ifdef OWN_LAB_SHARE261
    // Two residents. The one that runs gets the cards when the other rests.
    {
        w.shelf260.clear();
        for(auto &s:w.slots)s={};
        be.discard184();
        w.total198=40ull<<20;
        std::vector<int> x(9000,61),y(600,62),z(9000,63);
        auto rest=[&]{for(auto &s:w.slots)s.last261-=std::chrono::seconds(60);};
        auto stop=[&]{w.request("C "+std::to_string(rid));};
        auto leases=[&]{int n=0;for(unsigned i=0;i<4;++i)n+=be.pool.get(i).limit!=0;return n;};
        ask(0,1,x,131072,500);stop();
        ask(1,2,y,65536);
        assert(leases()==2);
        const auto parks=be.alone,saves=be.saved198;
        // A moment ago: both stay. Too little output: both stay. No RAM: both stay.
        x=grow(x,20,4);assert(ask(0,1,x,131072,500)==9000 && be.alone==parks && !be.borrowed);stop();
        rest();
        x=grow(x,20,4);ask(0,1,x,131072,100);assert(be.alone==parks);stop();
        rest();be.spare261=100;
        x=grow(x,20,4);ask(0,1,x,131072,500);assert(be.alone==parks && !be.borrowed && be.saved198==saves);stop();
        be.spare261=size_t(1)<<40;rest();
        x=grow(x,20,4);assert(ask(0,1,x,131072,500)==9060);
        assert(be.alone==parks+1 && be.borrowed && leases()==1 && be.saved198==saves+1);
        // The neighbour returns while the other still decodes, exactly where it was.
        y=grow(y,9,4);
        assert(ask(1,2,y,65536,1)==600 && !be.borrowed && leases()==2);
        stop();w.request("C "+std::to_string(rid-1));
        // Displaced by a wide prompt, back above it, then alone at zero again.
        ask(1,2,z,131072);assert(leases()==1 && w.slots[w.lane184[0]].host198);
        rest();
        const auto slid=be.slid;
        x=grow(x,20,4);assert(ask(0,1,x,131072,500)==9080);
        assert(be.slid==slid+1 && be.borrowed && leases()==1 && !w.lane184[0] && !be.pool.get(0).begin);
        stop();
        z=grow(z,20,4);assert(ask(1,2,z,131072)==9000);
    }
#endif
    // Many edited versions of one conversation must not push out a quiet one.
    {
        w.shelf260.clear();w.total198=400000;
        std::vector<int> quiet(9000,51),busy(9000,52);
        ask(0,3,quiet,524288);
        for(int i=0;i<30;i++){busy.push_back(1);busy[8000]=600+i;ask(0,3,busy,524288);}
        assert(ask(0,3,grow(quiet,5,2),524288)==9000);
    }
    // A request that has to wait changes nothing until it is admitted.
    for(int end=0;end<3;++end){
        w.shelf260.clear();
        for(int i=0;i<4;++i){w.slots[i]={};w.lane184[i]=i;}
        be.discard184();
        w.total198=40ull<<20;
        std::vector<int> x(9000,71),y(9000,72),z(9000,73);
        ask(0,1,x,524288,300000);w.request("C "+std::to_string(rid));
        ask(0,1,y,524288);                                      // x is on the shelf, y in the lane
        assert(ask(1,2,z,524288,300000)==0 && slot(1).rid && be.borrowed);
        const auto saves=be.saved198;
        const auto stamp=w.shelf260.at(0).used;
        x=grow(x,300,4);
        w.request("W 1 0 1");
        std::string s="D 9001 524288 0 300000 0 "+std::to_string(x.size());
        for(int v:x)s+=" "+std::to_string(v);
        w.request(s);
        auto intact=[&]{
            return w.shelf260.size()==1 && w.shelf260[0].held==std::vector<int>(9000,71) && w.shelf260[0].used==stamp &&
                   slot(0).held==y && !slot(0).rid && slot(1).rid && be.borrowed && be.saved198==saves;
        };
        assert(w.deferred184.size()==1 && intact());
        w.receive(false);                                         // still no room
        assert(w.deferred184.size()==1 && intact());
        if(!end){
            w.request("C 9001");assert(w.deferred184.empty() && intact());
            w.request("C "+std::to_string(rid));
            assert(ask(0,1,grow(y,20,4),524288)==9000);           // the lane is still warm
            assert(ask(0,1,x,524288)==9000 && w.shelf260.size()==1);
        } else {
            if(end==2)w.shelf260[0].used-=std::chrono::hours(7);  // expired while waiting
            w.request("C "+std::to_string(rid));
            w.receive(false);
            assert(w.deferred184.empty() && slot(0).rid==9001 && slot(0).used==(end==1?9000u:0u));
            assert(w.shelf260.size()==1 && w.shelf260[0].held==y);
            while(slot(0).rid && slot(0).anchor<0)w.prefill(w.lane184[0],true);
            assert(slot(0).held==x);w.request("C 9001");
        }
    }
    // Two running 256K clients fill the pool. Refusing a third changes nothing, whatever it would have reused.
    {
        w.shelf260.clear();
        for(int i=0;i<4;++i){w.slots[i]={};w.lane184[i]=i;}
        be.discard184();
        w.total198=40ull<<20;
        std::vector<int> x(4352,81),y(4352,82),p(700,83),q(700,84);
        ask(2,1,x,65536);ask(2,1,y,65536);
        assert(w.shelf260.size()==1 && w.shelf260[0].held==x && slot(2).held==y);
        ask(0,2,p,262144,200000);const int first=rid;
        ask(1,3,q,262144,200000);const int second=rid;
        assert(slot(0).rid && slot(1).rid && slot(0).cap==262144 && slot(1).cap==262144);
        const auto saves=be.saved198;
        const auto stamp=w.shelf260.at(0).used;
        const auto leases=be.layout195();
        const auto lane=w.lane184[2];
        auto refused=[&](const std::vector<int> &in){
            w.request("W 1 2 1");
            std::string s="D 9100 65536 2 1 0 "+std::to_string(in.size());
            for(int v:in)s+=" "+std::to_string(v);
            w.request(s);
            assert(!slot(2).rid && w.deferred184.empty() && w.lane184[2]==lane && be.saved198==saves && be.layout195()==leases);
            assert(w.shelf260.size()==1 && w.shelf260[0].held==x && w.shelf260[0].used==stamp && slot(2).held==y && slot(2).host198);
            assert(slot(0).rid==first && slot(1).rid==second);
        };
        refused(grow(x,1,4));                                     // from the shelf
        refused(grow(y,1,4));                                     // from the lane
        refused(std::vector<int>(700,85));                        // a short new prompt
        w.request("C "+std::to_string(first));
        assert(ask(2,1,grow(x,1,4),65536)==4352 && w.shelf260.size()==1 && w.shelf260[0].held==y);
        assert(ask(2,1,grow(y,1,4),65536)==4352);
        w.request("C "+std::to_string(second));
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
#ifdef OWN_LAB_SHARE261
        if(rng()%2)for(auto &s:w.slots)s.last261-=std::chrono::seconds(60);
#endif
        const auto used=ask(owner,v.space,v.t,v.cap,rng()%3==0?(v.cap==524288 && rng()%2?300000:500):1);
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
#ifdef OWN_LAB_SHARE261
    std::printf("alone=%u slid=%u\n",be.alone,be.slid);
#endif
}
