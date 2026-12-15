// Exercise the native adapter's real admission/commit/retirement code with
// a deterministic model that deliberately proposes a suffix beyond EOS.
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <cstdint>
static double now(){ static double time=0; return time+=.06; }
namespace own41 {
struct Backend41 {
    long dr_keep_from=-1,pos=0, saved[4]{};
    unsigned active=0, quantum=0;
    bool safe=true,trace_on=false;
    std::vector<int64_t> comp_ids, histories[4];
    int to_commit=0;
    bool stop=true, mismatch=false;
    void init76(unsigned){}
    void finish76(){assert(safe);}
    void bind76(unsigned user,bool fresh,bool,unsigned q){
        assert(safe && user<4 && !to_commit);
        saved[active]=pos;
        histories[active]=comp_ids;
        active=user;
        pos=fresh?0:saved[user];
        comp_ids=fresh?std::vector<int64_t>{}:histories[user];
        quantum=q;
        safe=false;
    }
    void drain76(){assert(!safe && !to_commit && pos==long(comp_ids.size())); safe=true;}
    int chunk36(const std::vector<int>& tokens,const std::vector<int32_t>&,int){
        comp_ids.insert(comp_ids.end(),tokens.begin()+pos,tokens.begin()+pos+quantum);
        pos+=quantum;
        return pos==long(tokens.size())?tokens.back():-1;
    }
    std::vector<float> logits76(){return {0,0};}
    void draft_tp(int anchor,int *d,int n,float *conf,int) {
        for(int i=0;i<n;++i) d[i]=anchor+i+1,conf[i]=1;
    }
    void decode_verify_tp(const int *x,int n,int *y){
        to_commit=n;
        for(int i=0;i<n;++i) y[i]=(stop && i==2)?1:x[i]+1+(mismatch && i==0);
    }
    void commit_block(int n) {assert(n>0 && n<=to_commit); pos+=n; to_commit=0;}
};
}
#include "../../engine/planning/dsv41-fixtures/native76.hpp"
int main() {
    using namespace native76;
    Model m;
    std::vector<int32_t> map(8192);
    auto one=[](int start,unsigned user,unsigned limit,unsigned cancel=0) {
        return Job{user,limit,std::vector<int>(2048,start),0,cancel};
    };
    auto emit=[](Work,Event e,const std::vector<int>& ids,double){
        assert(ids.size()==e.emitted && (!e.cancelled || ids.empty()));
    };
    std::vector<Job> jobs{one(10,0,20),one(20,1,1)};
    run(m,map,1,4096,2,256,100,jobs,emit);
    assert(jobs[0].output==std::vector<int>({10,11,12,1}));
    assert(jobs[1].output==std::vector<int>({20}));
    assert((m.active==0 ? m.pos : m.saved[0])==2051);
    assert((m.active==0 ? m.comp_ids : m.histories[0]).size()==2051);
    m.stop=false;
    for(unsigned n=1;n<=64;++n) {
        m.mismatch=n%2;
        jobs={one(12,0,40,2),one(200,1,n),one(400,0,23)};
        run(m,map,1,4096,2,2048,0,jobs,emit);
        assert(jobs[0].cancelled && jobs[0].rounds==2 && !jobs[2].cancelled);
        assert(jobs[0].generation!=jobs[2].generation);
        assert(jobs[1].output.size()==n && jobs[2].output.size()==23);
        assert(jobs[2].output.front()==400);
    }
    for(int t : {-1,8192}) {
        jobs={one(t,0,30)};
        bool rejected=false;
        try {run(m,map,1,4096,2,256,0,jobs,emit);}
        catch (const std::runtime_error&){rejected=true;}
        assert(rejected && m.safe);
    }
    std::puts("PASS adapter: truncation at EOS, lengths 1..64, mismatched guesses, cancellation, reuse, invalid tokens");
}
