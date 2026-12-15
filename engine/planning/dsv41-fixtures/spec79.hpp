#pragma once
namespace native76 {
static int trial79(Model &be,const std::vector<int32_t>& map,int eos,int context) {
    constexpr int steps=15;
    std::vector<int> input[4];
    for(int u=0;u<4;++u) {
        std::ifstream file("/src/build/prompt76-"+std::to_string(u));
        int token;
        while(file>>token) {
            check(unsigned(token)<map.size(),"fixture token");
            input[u].push_back(token);
        }
        check(file.eof() && input[u].size()==2048 && context>2048+steps*4+8,"fixture bounds");
        for(int j=0;j<u;++j) check(input[j]!=input[u],"duplicate prompt");
    }
    be.trace_on=false;
    const bool pool=std::getenv("OWN_KV83")!=nullptr;
    be.init76(4,pool);
    for(int n:{2,4}) {
        int w=8/n;
        Model::Round79 ref[4][steps]{};
        std::vector<float> logits[4];
        int first[4]{};
        auto start=[&](int owner,bool packed) {
            be.bind76(owner,true,true,2048,input[owner].size(),64);
            be.dr_keep_from=2048-128;
            double start=now();
            int id=be.chunk36(input[owner],map,256);
            be.drain76();
            double elapsed=(now()-start)*1000;
            check(id!=eos && unsigned(id)<map.size(),"initial token");
            auto v=be.logits76();
            if(!packed) {
                first[owner]=id;
                logits[owner]=v;
            } else check(id==first[owner] && !std::memcmp(v.data(),logits[owner].data(),v.size()*4),"prompt parity");
            std::fprintf(stderr,"start79 users=%d owner=%d packed=%d ms=%.3f\n",n,owner,int(packed),elapsed);
            return id;
        };
        auto step=[&](int width,int base,int tick,int *anchors) {
            double begin=now();
            auto r=be.spec79(width,w,anchors,map,eos);
            double ms=(now()-begin)*1000;
            int kept=0,mask=0;
            for(int t=0;t<width;++t) {
                const int u=base+t,i=t*w,k=r.keep[t];
                auto &a=ref[u][tick];
                if(width==1) a=r;
                check(k>=1 && k<=w && k==a.keep[0],"commit parity");
                check(!std::memcmp(a.tokens,r.tokens+i,w*sizeof(int32_t)),"draft token parity");
                check(!std::memcmp(a.confidence,r.confidence+i,w*sizeof(float)),"draft score parity");
                check(!std::memcmp(a.predictions,r.predictions+i,w*sizeof(int32_t)),"target parity");
                kept+=k;mask|=k<<(3*t);
                anchors[t]=r.predictions[i+k-1];
                check(anchors[t]!=eos,"early EOS");
            }
            std::fprintf(stderr,"step79 users=%d width=%d base=%d tick=%d ms=%.4f bytes=%llu bypass=%llu kept=%d mask=%d\n",
                    n,width,base,tick,ms,(unsigned long long)r.bytes,(unsigned long long)r.bypass,kept,mask);
        };
        for(int u=0;u<n;++u) {
            int id=start(u,false);
            for(int t=0;t<steps;++t)step(1,u,t,&id);
            be.finish76();
        }
        int ids[4]{};
        for(int u=0;u<n;++u)ids[u]=start(u,true);
        for(int t=0;t<steps;++t)step(n,0,t,ids);
        be.finish76();
        std::fprintf(stderr,"pass79 users=%d stride=%d steps=%d\n",n,w,steps);
        if(n==4) {
            const int expected82=first[2];
            be.prompt81(input,map,first,logits);
            for(int t=0;t<4;++t) step(4,0,t,first);
            be.finish76();
            std::fprintf(stderr,"tail81 exact\n");
#include "continuous82.inc"
        }
    }
    if(pool)be.finish83();
    std::fprintf(stderr,"spec79 complete\n");
    return 0;
}
}
