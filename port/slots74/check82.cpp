// CPU abuse cases against the same scripted turnover used on the GPU.
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>
static void check(bool valid,const char *reason) { if(!valid)throw std::runtime_error(reason); }
static double now() { static double x=0;return x+=0.1; }
struct Mock {
    struct Response {
        int32_t tokens[8]{}, predictions[8]{};
        float confidence[8]{};
        int keep[4]{};
    };
    int dr_keep_from=-1, position[4]={4,4,4,4},source[4]={0,1,2,3};
    int wrong, stages=0;
    bool safe=true;
    static Response expected(int owner,int pos) {
        Response r;
        r.keep[0]=1+((owner+pos)%2);
        for(int i=0;i<2;++i) {
            r.tokens[i]=1000*owner+10*pos+i;
            r.predictions[i]=1000*owner+10*(pos+1);
            r.confidence[i]=float(1+owner+pos+i)/64;
        }
        return r;
    }
    void bind76(unsigned u,bool fresh,bool prompt,unsigned width,unsigned input,unsigned output) {
        assert(u==0 && fresh==(stages==0) && safe && prompt && width==256 && input==2048 && output==384);
        safe=false;
        if(fresh) {source[0]=2;position[0]=0;}
    }
    int chunk36(const std::vector<int>&,const std::vector<int>&,int) {
        assert(!safe && dr_keep_from==1920);
        ++stages;
        return stages==8?2000:-1;
    }
    void drain76(){assert(!safe);safe=true;}
    void finish76(){assert(safe && stages==8);}
    std::vector<float> logits76(){return {0.25f,wrong==3?0.25f:0.5f};}
    Response spec79(int n,int width,int *anchors,const std::vector<int>&,int,unsigned *owners,int *limits) {
        assert(safe && width==2 && n>0 && n<=4);
        Response r;
        for(int i=0;i<n;++i) {
            unsigned u=owners[i];
            auto v=expected(source[u],position[u]++);
            assert(anchors[i]==v.tokens[0]);
            r.keep[i]=std::min(limits[i],v.keep[0]);
            for(int j=0;j<2;++j) {
                r.tokens[2*i+j]=v.tokens[j];
                r.predictions[2*i+j]=v.predictions[j];
                r.confidence[2*i+j]=v.confidence[j];
            }
        }
        if(wrong==1 && n==3)std::swap(r.predictions[0],r.predictions[2]);
        if(wrong==2 && stages==8)r.confidence[0]=0;
        if(wrong==4 && n==1)r.keep[0]=0;
        return r;
    }
};
static void scenario(int wrong) {
    Mock be;
    be.wrong=wrong;
    int first[]={40,1040,2040,3040},expected82=2000,eos=-2;
    std::vector<int> input[4],map(2);
    input[2].resize(2048);
    std::vector<float> logits[4];logits[2]={0.25f,0.5f};
    Mock::Response ref[4][15];
    for(int u=0;u<4;++u)for(int t=0;t<15;++t)ref[u][t]=Mock::expected(u,t);
#include "../../engine/planning/dsv41-fixtures/continuous82.inc"
}
int main() {
    scenario(0);
    for(int test=1;test<=4;++test) {
        bool rejected=false;
        try {scenario(test);}catch(const std::runtime_error&) {rejected=true;}
        assert(rejected);
    }
    std::puts("PASS owner rotation, replacement, negative cases for prompt logits, confidence, target IDs and counts");
}
