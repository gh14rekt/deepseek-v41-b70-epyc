#pragma once
namespace native76 {
// One deterministic target step per owner. Keep reference data in memory.
// Compare complete logits in the first four rounds, and the token ID on
// every round. Seed different absolute positions before the packed part.
static int trial78(Model &be,const std::vector<int32_t>& map,int eos,int context) {
    constexpr int steps=36, snapshots=4;
    std::vector<int> input[4],expected[4];
    std::vector<std::vector<float>> logits[4];
    for(int u=0;u<4;++u) {
        std::ifstream file("/src/build/prompt76-"+std::to_string(u));
        int token;
        while(file>>token) {
            check(unsigned(token)<map.size(),"fixture token");
            input[u].push_back(token);
        }
        check(file.eof() && input[u].size()==2048 && context>2048+steps+4,"fixture bounds");
        for(int j=0;j<u;++j)check(input[j]!=input[u],"duplicate prompt");
    }
    be.trace_on=false;
    be.init76(4);
    auto start=[&](int owner,int width) {
        be.bind76(owner,true,true,2048);
        be.dr_keep_from=2048-128;
        int id=be.chunk36(input[owner],map,256);
        be.drain76();
        check(id!=eos && unsigned(id)<map.size(),"initial token");
        auto v=be.logits76();
        if(width==1) {
            expected[owner].push_back(id);
            logits[owner].push_back(v);
        } else check(id==expected[owner][0] && !std::memcmp(v.data(),logits[owner][0].data(),v.size()*4),"prompt parity");
        std::fprintf(stderr,"start78 width=%d owner=%d\n",width,owner);
        return id;
    };
    auto advance=[&](int width,int base,int tick,int *ids,bool ref,bool seed) {
        double begin=now();
        auto a=be.greedy78(width,ids,map,tick<snapshots);
        double ms=(now()-begin)*1000;
        for(int t=0;t<width;++t) {
            int u=base+t;
            check(a.ids[t]!=eos && unsigned(a.ids[t])<map.size(),"early eos");
            int idx=seed?tick+1:tick+1+u;
            ids[t]=a.ids[t];
            if(ref) {
                expected[u].push_back(ids[t]);
                if(tick<snapshots)logits[u].push_back(a.logits);
            } else {
                check(expected[u].at(idx)==ids[t],"decode id");
                if(tick<snapshots) {
                    const auto &v=logits[u].at(idx);
                    check(!std::memcmp(v.data(),a.logits.data()+t*map.size(),map.size()*4),"decode logits");
                }
            }
        }
        std::fprintf(stderr,"step78 width=%d base=%d tick=%d seed=%d ms=%.4f reads=%llu bytes=%llu bypass=%llu\n",
            width,base,tick,int(seed),ms,(unsigned long long)a.reads,(unsigned long long)a.bytes,(unsigned long long)a.bypass);
    };
    for(int u=0;u<4;++u) {
        int id=start(u,1);
        for(int t=0;t<u;++t)advance(1,u,t,&id,true,true);
        for(int t=0;t<steps;++t)advance(1,u,t,&id,true,false);
        be.finish76();
    }
    for(int n:{2,4}) {
        int ids[4]{};
        for(int u=0;u<n;++u) {
            ids[u]=start(u,n);
            for(int t=0;t<u;++t)advance(1,u,t,ids+u,false,true);
        }
        for(int t=0;t<steps;++t)advance(n,0,t,ids,false,false);
        be.finish76();
        std::fprintf(stderr,"pass78 width=%d steps=%d snapshots=%d\n",n,steps,snapshots);
    }
    std::fprintf(stderr,"packed78 complete\n");
    return 0;
}
}
