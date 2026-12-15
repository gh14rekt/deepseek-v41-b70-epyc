#pragma once
namespace native76 {
// Rolling estimate of tokens emitted per verifier row for wide pairs.
// Reconsider the wider policy after a short exploration interval.
struct Adaptive86 {
    double rate[4]{0.84,0.84,0.84,0.84};
    unsigned turn=0;
    int width(unsigned count,const unsigned *owners) {
        double mean=0;
        for(unsigned i=0;i<count;++i)mean+=rate[owners[i]]/count;
        if(count==1)return mean>.78?8:6;
        if(count==2)return mean>.38?4:2;
        return mean>.72 || ++turn%8==0?4:2;
    }
    void update(unsigned u,int kept,int width,int left) {
        if(left>=width) rate[u]=.75*rate[u]+.25*double(kept-1)/(width-1);
    }
};
static int trial86(Model &be,const std::vector<int32_t>& map,int eos) {
    std::vector<int> input[4],ref[4];
    std::vector<float> logits[4];
    for(int u=0;u<4;++u) {
        std::ifstream file("/src/build/prompt76-"+std::to_string(u));
        int token;
        while(file>>token) {
            check(unsigned(token)<map.size(),"fixture token");
            input[u].push_back(token);
        }
        check(file.eof() && input[u].size()==2048,"fixture length");
        for(int j=0;j<u;++j)check(input[u]!=input[j],"duplicate prompt");
    }
    be.trace_on=false;
    be.init76(4,true);
    constexpr int target=40;
    using R=Model::Round79;
    std::vector<R> control[2];
    // Same four sequences and output limits throughout. Two shapes have
    // individual control traces for exact proposal and target checks.
    for(int test=0;test<=6;++test) {
        const int shape=test%2;
        be.grouped86=test>=2;
        be.partial86=test>=4;
        std::vector<int> out[4];
        Adaptive86 policy;
        for(int u=0;u<4;++u) {
            be.bind76(u,true,true,2048,2048,64);
            be.dr_keep_from=2048-128;
            int id=be.chunk36(input[u],map,256);
            be.drain76();
            check(id!=eos && unsigned(id)<map.size(),"first token");
            auto v=be.logits76();
            if(!test)logits[u]=v;
            else check(!std::memcmp(v.data(),logits[u].data(),v.size()*4),"prompt logits");
            out[u].push_back(id);
        }
        int cursor=0,tick=0;
        const double begin=now();
        for(;;) {
            unsigned owners[4]{};
            int n=0,limits[4]{},anchors[4]{};
            for(int j=0;j<4;++j) {
                unsigned u=(cursor+j)%4;
                if(out[u].size()>=target+1 || out[u].back()==eos)continue;
                limits[n]=target+1-int(out[u].size());
                anchors[n]=out[u].back();
                owners[n++]=u;
            }
            if(!n)break;
            int w=test==6?policy.width(n,owners):shape?4:2;
            n=std::min(n,8/w);
            cursor=(owners[n-1]+1)%4;
            double t=now();
            auto r=be.spec79(n,w,anchors,map,eos,owners,limits);
            double end=now();
            if(test<2)control[shape].push_back(r);
            else if(test<6) {
                const auto &a=control[shape].at(tick);
                check(!std::memcmp(a.tokens,r.tokens,sizeof r.tokens),"proposal parity");
                check(!std::memcmp(a.predictions,r.predictions,sizeof r.predictions),"target parity");
                check(!std::memcmp(a.confidence,r.confidence,sizeof r.confidence),"draft confidence parity");
                check(!std::memcmp(a.keep,r.keep,sizeof r.keep),"commit parity");
                check(test<4 ? r.bytes==a.bytes : r.bytes<=a.bytes,"traffic regression");
            }
            unsigned mask=0,kept=0;
            for(int i=0;i<n;++i) {
                int u=owners[i];
                policy.update(u,r.keep[i],w,limits[i]);
                for(int j=0;j<r.keep[i];++j)out[u].push_back(r.predictions[w*i+j]);
                mask|=1u<<u;
                kept+=r.keep[i];
            }
            std::fprintf(stderr,"round86 mode=%d tick=%d n=%d w=%d mask=%u kept=%u elapsed_ms=%.4f ms=%.4f draft_ms=%.4f bytes=%llu bypass=%llu\n",
                        test,tick++,n,w,mask,kept,1000*(end-begin),1000*(end-t),r.draft_ns*1e-6,
                        (unsigned long long)r.bytes,(unsigned long long)r.bypass);
            check(tick<=target*4,"no progress");
        }
        be.finish76();
        for(int u=0;u<4;++u) {
            if(!test)ref[u]=out[u];
            check(out[u]==ref[u],"committed output parity");
        }
        std::fprintf(stderr,"pass86 mode=%d rounds=%d\n",test,tick);
    }
    be.finish83();
    std::fprintf(stderr,"batch86 complete\n");
    return 0;
}
}
