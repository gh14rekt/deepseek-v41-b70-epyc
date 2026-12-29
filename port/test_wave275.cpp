// Eight cards run the schedule of wave275.hpp. Every pair of accesses to the same memory, one of them a write, must be
// ordered by the queues, the producer events, the host joins or the flags the cards raise for each other. No use is made
// of the join of all ranks between two slots, so the order must hold without it.
#include "wave275.hpp"
#include "plan179.hpp"
#include "plan181.hpp"
#include <bitset>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <tuple>
#include <vector>
constexpr int cards=8;
struct Access { int node; bool write; };
struct World {
    std::vector<std::vector<int>> out;
    std::vector<std::string> name;
    std::map<std::tuple<int,std::string>,std::vector<Access>> mem;          // (card, region) -> accesses
    int add(std::string n){ out.emplace_back();name.push_back(std::move(n));return int(out.size())-1; }
    void edge(int a,int b){ if(a>=0 && b>=0)out[a].push_back(b); }
    void use(int node,int card,const std::string &r,bool w){ mem[{card,r}].push_back({node,w}); }
};
enum Break { sound,one_act,one_out,early_push,one_tag,one_half,late_pack,one_plane };
struct Card {
    World &w;int c;Break broken;int n,half;                                // half: mode276, 2 = activations, 4 = carried outputs, 8 = exchanges on the compute queue in FP16
    Card(World &world,int card,Break b,int width,int wire):w(world),c(card),broken(b),n(width),half(wire){}
    int queue=-1,copy=-1,host=-1;                                          // last node of the compute queue, copy list, host
    std::map<int,int> raise,waitv;                                         // by exchange number
    int seq=0;
    wave275::Count count;
    std::string act(int s)const{ return broken!=one_act && wave275::act(s)?"engram":"act"; }
    std::string ob(int s)const{ return broken!=one_out && wave275::out(s,n)?"oa":"ob"; }
    std::string tag(int s)const{ return "tag"+std::to_string(broken==one_tag?0:wave275::act(s)); }
    std::string hact(int s)const{ return "half act"+std::to_string(broken==one_half?0:wave275::act(s)); }
    std::string hob(int s)const{ return "half out"+std::to_string(broken==one_half?0:wave275::out(s,n)); }
    static std::string part(const std::string &r,int k){ return r+"/"+std::to_string(k); }
    int kernel(const std::string &n){ int k=w.add(n+" c"+std::to_string(c));w.edge(queue,k);w.edge(host,k);queue=k;return k; }
    void rendezvous(int id,const std::string &n){                           // the flags of one exchange: raise, then wait
        raise[id]=kernel(n+" raise");waitv[id]=kernel(n+" wait");
    }
    void gate(int s){ int k=kernel("gate"+std::to_string(s));w.use(k,c,"gate",true);w.use(k,c,"group"+std::to_string(s&1),true); }
    void swiglu(int s){ int k=kernel("swiglu"+std::to_string(s));w.use(k,c,"gate",false);w.use(k,c,part(act(s),c),true); }
    void push(int s,int carried){
        if(broken==sound)count.push(s,carried);
        const int id=++seq;
        const bool a16=half&2,o16=carried>=0 && (half&4);
        const std::string act_wire=a16?hact(s):act(s),out_wire=carried<0?"":o16?hob(carried):ob(carried);
        auto pack=[&]{
            if(a16){ int k=kernel("pack act"+std::to_string(s));w.use(k,c,part(act(s),c),false);w.use(k,c,part(act_wire,c),true); }
            if(o16){ int k=kernel("pack out"+std::to_string(carried));w.use(k,c,part(ob(carried),c),false);w.use(k,c,part(out_wire,c),true); }
        };
        if(broken!=late_pack)pack();
        int ready=kernel("ready"+std::to_string(s));w.use(ready,c,"source",true);
        if(broken==late_pack)pack();
        int k=w.add("X3 "+std::to_string(s)+" c"+std::to_string(c));w.edge(copy,k);w.edge(ready,k);w.edge(host,k);
        w.use(k,c,part(act_wire,c),false);
        if(carried>=0)w.use(k,c,part(out_wire,c),false);
        for(int d=0;d<cards;++d)if(d!=c){ w.use(k,d,part(act_wire,c),true);if(carried>=0)w.use(k,d,part(out_wire,c),true); }
        int t=w.add("tag "+std::to_string(s)+" c"+std::to_string(c));w.edge(k,t);w.use(t,c,"source",false);
        for(int d=0;d<cards;++d)if(d!=c)w.use(t,d,part(tag(s),c),true);
        copy=t;current=id;
    }
    unsigned turn=0;                                                       // of the two planes of the compute queue's exchanges
    int current=0;                                                         // the exchange now under way
    void join(int s){
        if(broken==sound)count.join(s);
        int h=w.add("host "+std::to_string(s)+" c"+std::to_string(c));w.edge(copy,h);w.edge(host,h);host=h;
        rendezvous(current,"fence"+std::to_string(s));
        int k=kernel("check"+std::to_string(s));for(int d=0;d<cards;++d)if(d!=c)w.use(k,c,part(tag(s),d),false);
        auto unpack=[&](const std::string &from,const std::string &to){
            int u=kernel("unpack "+to+std::to_string(s));
            for(int d=0;d<cards;++d){ w.use(u,c,part(from,d),false);w.use(u,c,part(to,d),true); }
        };
        if(half&2)unpack(hact(s),act(s));
        if(s>=2 && (half&4))unpack(hob(s-2),ob(s-2));
    }
    void direct(int s){
        if(broken==sound)count.direct(s);
        gather(ob(s),"X4 "+std::to_string(s));
    }
    void down(int s){
        if(broken==sound)count.down(s);
        int k=kernel("down"+std::to_string(s));w.use(k,c,"group"+std::to_string(s&1),false);
        for(int d=0;d<cards;++d)w.use(k,c,part(act(s),d),false);
        w.use(k,c,part(ob(s),c),true);
    }
    void post(int s){
        if(broken==sound)count.post(s);
        int k=kernel("post"+std::to_string(s));for(int d=0;d<cards;++d)w.use(k,c,part(ob(s),d),false);
    }
    // The attention half of the layer: its two exchanges per slot use three of the same regions.
    void gather(const std::string &r,const std::string &n){
        const std::string wire=half&8?"half direct"+std::to_string(broken==one_plane?0:turn++&1):r;
        if(half&8){ int k=kernel("pack "+n);w.use(k,c,part(r,c),false);w.use(k,c,part(wire,c),true); }
        const int id=++seq;int k=kernel(n);w.use(k,c,part(wire,c),false);
        for(int d=0;d<cards;++d)if(d!=c)w.use(k,d,part(wire,c),true);
        rendezvous(id,n);
        if(half&8){
            int u=kernel("unpack "+n);
            for(int d=0;d<cards;++d){ w.use(u,c,part(wire,d),false);w.use(u,c,part(r,d),true); }
        }
    }
    void attention(int s){
        const std::string a=s&1?"act":"oa";
        int k=kernel("output a"+std::to_string(s));w.use(k,c,part(a,c),true);
        gather(a,"X1 "+std::to_string(s));
        k=kernel("output b"+std::to_string(s));for(int d=0;d<cards;++d)w.use(k,c,part(a,d),false);
        w.use(k,c,part("ob",c),true);
        gather("ob","X2 "+std::to_string(s));
        k=kernel("attention post"+std::to_string(s));for(int d=0;d<cards;++d)w.use(k,c,part("ob",d),false);
    }
};
static int races(Break broken,int n,bool show,int wire=0){
    World w;std::vector<Card> all;
    for(int c=0;c<cards;++c)all.push_back(Card(w,c,broken,n,wire));
    for(int layer=0;layer<2;++layer){
        for(int s=0;s<n;++s)for(auto &x:all)x.attention(s);
        for(int s=0;s<n;++s)for(auto &x:all){
            if(broken==sound)x.count.enter(0,layer+3,s,n);
            if(broken==early_push && s && s+1<n){                             // the next exchange leaves before this one's flags
                x.gate(s+1);x.swiglu(s+1);const int was=x.current;x.push(s+1,s-1);const int now=x.current;
                x.current=was;x.join(s);x.current=now;if(s>=2)x.post(s-2);x.down(s);
            }else wave275::visit(s,n,x);
            if(broken==sound)x.count.leave(s);
        }
    }
    for(auto &x:all)x.attention(0);                                         // the first slot of a layer that follows
    if(broken==sound)for(auto &x:all)x.count.done(2);
    for(auto &x:all)for(auto &[id,node]:x.waitv)for(auto &y:all)if(&x!=&y)w.edge(y.raise.at(id),node);
    // Reachability. Nodes were not added in topological order across cards, so sort first.
    const int nodes=int(w.out.size());std::vector<int> in(nodes),order;
    for(auto &v:w.out)for(int b:v)++in[b];
    for(int i=0;i<nodes;++i)if(!in[i])order.push_back(i);
    for(size_t i=0;i<order.size();++i)for(int b:w.out[order[i]])if(!--in[b])order.push_back(b);
    if(int(order.size())!=nodes){ std::fprintf(stderr,"the cards wait for each other\n");return -1; }
    static constexpr int most=16384;if(nodes>most){ std::fprintf(stderr,"%d nodes\n",nodes);std::exit(1); }
    std::vector<std::bitset<most>> reach(nodes);
    for(int i=nodes;i--;)for(int b:w.out[order[i]]){ reach[order[i]]|=reach[b];reach[order[i]].set(b); }
    int bad=0;long pairs=0;
    for(auto &[where,v]:w.mem)for(size_t i=0;i<v.size();++i)for(size_t j=0;j<i;++j){
        if((!v[i].write && !v[j].write) || v[i].node==v[j].node)continue;
        ++pairs;
        if(!reach[v[i].node][v[j].node] && !reach[v[j].node][v[i].node]){
            if(show && bad<6)std::fprintf(stderr,"  race on %s of card %d: %s, %s\n",std::get<1>(where).c_str(),std::get<0>(where),w.name[v[j].node].c_str(),w.name[v[i].node].c_str());
            ++bad;
        }
    }
    if(show)std::printf("%d slots: %d steps, %ld pairs, %d races\n",n,nodes,pairs,bad);
    return bad;
}
template<class F> static bool refuses(F f){ try{ f(); }catch(const std::runtime_error&){ return true; } return false; }
// The posts of all layers with the real layer sets and the real ledger 181. The resident layers go through the visits.
struct Posts {
    int n;
    post181::Ledger ledger;
    unsigned skipped=0,posts=0;
    bool trial181(int l)const{ return n==16 && post181::saves(l); }
    int *send181(int,int l,int s,bool &pp,int *x){
        if(!trial181(l))return x;
        ledger.push(0,l,unsigned(s));
        ++skipped;pp=false;
        return x;
    }
};
struct PostOnly {
    Posts &e;int l;
    void gate(int){} void swiglu(int){} void push(int,int){} void join(int){} void down(int){} void direct(int){}
    void post(int s){ int x=0;wave275::no_collapse(e,0,l,s,&x);++e.posts; }
};
static bool collapses(int n){
    Posts e{n,{}};unsigned layers=0;
    for(int l=2;l<=20;++l){
        if(e.trial181(l-1))for(int s=0;s<n;++s)e.ledger.pull(0,l,unsigned(s));
        if(ff179::resident(l)){ ++layers;for(int s=0;s<n;++s)wave275::visit(s,n,PostOnly{e,l}); }
        else for(int s=0;s<n;++s){ bool pp=true;int x=0;e.send181(0,l,s,pp,&x); }
    }
    e.ledger.check(n==16);
    return layers==15 && e.posts==15u*unsigned(n) && e.skipped==(n==16?256u:0u);
}
int main(){
    for(int n=2;n<=wave275::most;++n)if(!collapses(n)){ std::fprintf(stderr,"FAIL collapse, %d slots\n",n);return 1; }
    for(int wire:{0,2,4,6,8,14}){
        std::printf("mode276 %d\n",wire);
        for(int n=2;n<=wave275::most;++n)if(races(sound,n,true,wire)){ std::fprintf(stderr,"FAIL\n");return 1; }
    }
    // The search must see the faults it is there for.
    for(Break b:{one_act,one_out,early_push,one_tag}){
        const int r=races(b,16,false);
        std::printf("broken variant %d: %d races\n",int(b),r);
        if(r<=0){ std::fprintf(stderr,"FAIL not noticed\n");return 1; }
    }
    for(Break b:{one_half,late_pack})for(int wire:{2,4}){
        const int r=races(b,16,false,wire);
        std::printf("broken variant %d, mode276 %d: %d races\n",int(b),wire,r);
        if(r<=0){ std::fprintf(stderr,"FAIL not noticed\n");return 1; }
    }
    if(const int r=races(one_plane,16,false,8);r<=0){ std::fprintf(stderr,"FAIL not noticed\n");return 1; }
    else std::printf("broken variant %d, mode276 8: %d races\n",int(one_plane),r);
    wave275::Count c;
    const bool ok=refuses([&]{ auto x=c;x.enter(0,3,1,16); }) && refuses([&]{ auto x=c;x.enter(0,3,0,1); }) &&
        refuses([&]{ auto x=c;x.enter(0,3,0,16);x.join(0); }) && refuses([&]{ auto x=c;x.done(1); }) &&
        refuses([&]{ auto x=c;x.enter(0,3,0,16);x.push(0,-1);x.push(1,-1); }) &&
        refuses([&]{ auto x=c;x.enter(0,3,0,16);x.push(0,-1);x.join(0);x.push(1,0); }) &&
        refuses([&]{ auto x=c;x.enter(0,3,0,16);x.push(0,-1);x.down(0); });
    static_assert(wave275::out(15,16)==0 && wave275::out(1,2)==0 && wave275::saved(16)==14 && wave275::saved(2)==0);
    if(!ok){ std::fprintf(stderr,"FAIL order\n");return 1; }
    std::puts("wave275 PASS");
}
