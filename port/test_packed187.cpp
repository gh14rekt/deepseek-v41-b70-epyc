#include <algorithm>
#include <array>
#include <cassert>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include "limits183.hpp"
#ifndef OLD187
#include "packed187.inc"
#endif
using namespace std;
namespace ops41sycl { struct CidxFillM {unsigned m; int *lens;}; }
struct Mock {
    static constexpr int MTX=256;
    static constexpr size_t row148=cap183::prompt+64,block148=2048+64;
    static inline thread_local int px_tok=0;
    struct Scratch {float *score;uint8_t *cand;};
    struct { bool px=false,idx_split=false,idx_dsplit=false,dev_index_check=false,mt_dsplit=false; int idx_cand=1; } o;
    struct {int limit=0;} borrowed95,span98;
    struct {int slot=0;} range36;
    struct {int hd=512;} g;
    struct {bool ordered=true;bool is_in_order()const{return ordered;}} qs[1];
    struct {int kv_state=0,score_state=0;} sc[1];
    struct {int lengths[1]{},kv[1]{},ik[1]{},win[1]{},key[1]{},score[1]{};} parked76[4];
    int tlen[1]{},ckv_mirror[1]{},ik_mirror[1]{},ring[1]{};
    unsigned bound76=0,owner79[4]{0,1,2,3};
    bool mt_heads=true,mt_small=true,ixr_on=false,dr_step=false,active36=false;
    long pos=0,mlen[1][1][8]{};
    vector<Scratch> scm[1];
    int32_t *cidxm[1][1],*blm[1];
    bool active146()const{return false;}bool share147()const{return true;}
    ptrdiff_t shift=0;
    void offset79(int, ptrdiff_t delta){shift+=delta;}
    int* lens_arg(int,int*s,unsigned){return s;}
    void launch(int,size_t,int,ops41sycl::CidxFillM,int32_t*){}
    void ix_split(unsigned,unsigned*,unsigned*){throw runtime_error("unexpected split");}
    bool seen[8]{};
#include "extracted.inc"
    vector<float> scores=vector<float>(score154);
    vector<uint8_t> marks=vector<uint8_t>(marks154);
    vector<int32_t> blocks=vector<int32_t>(8*block148);
    vector<int32_t> lists=vector<int32_t>(8*512);
    Mock(){
        for(int i=0;i<8;i++)scm[0].push_back({scores.data()+i*native154,marks.data()+i*native154});
        cidxm[0][0]=lists.data();blm[0]=blocks.data();
        for(int i=0;i<4;i++)parked76[i].lengths[0]=i;
    }
    void reset(){px_tok=MtN::half=0;fill(begin(seen),end(seen),false);shift=0;tlen[0]=0;for(int u=0;u<4;u++)parked76[u].lengths[0]=u;}
    void run(int n,int width,long a,long b){
        reset();
        stride79=width;mt_n=packed78=n*width;
        int visits=0;
        for(int i=0;i<min(8,n*width);i++)position78[i]=(i/width%2 ? b:a)+i%width;
        attention_rows78(0,[&](int count,long base,const Scratch &s,size_t first){
            assert(count==width && first==size_t(visits*width) && base==position78[first] && &s==&scm[0][first]);
            assert(tlen[0]==int(width==1 ? unsigned(visits):owner79[visits]));
            assert(shift==(width>1 ? ptrdiff_t(first+visits)*512:0));
            ++visits;
            for(int j=0;j<count;j++)mlen[0][0][first+j]=base+j;
            tpm_index(20,0,0,false,0);
        });
        assert(!px_tok && !MtN::half && !shift && visits==n && tlen[0]==0);
        for(int i=0;i<n*width;i++){
            long maxpos=position78[(i/width+1)*width-1];
            assert(seen[i]==(maxpos>512));
            if(!seen[i])continue;
            auto last=size_t(i)*native154+maxpos+63;
            assert(scores[last]==i && marks[last]==i+10);
            assert(blocks[(i+1)*block148-1]==i+20 && lists[(i+1)*512-1]==i+30);
        }
    }
};
int main(){
    Mock m;
    auto expect=[&](auto fn,string reason){
        bool failed=false;
        try{fn();}catch(const runtime_error &e){assert(reason==e.what());failed=true;}
        m.reset();assert(failed);
    };
#ifdef OLD187
    m.run(2,4,50,100);
    m.run(2,4,40000,100);
    expect([&]{m.run(2,4,100,40000);},"154 needs bounded scratch");
    expect([&]{m.run(2,4,40000,40000);},"154 needs bounded scratch");
    cout<<"186c reproduced 154 for a long second owner, short second owner OK\n";
#else
    unsigned ntests=0,shapes=0;
    for(int p=-1;p<=10;p++)for(int w=-1;w<=9;w++)for(int r=-1;r<=9;r++){
        bool valid=false;
        for(int n=2;n<=4;n++)for(int stride:{1,2,4})for(int u=0;u<n;u++)
            valid|=p<=8 && p==n*stride && stride==w && r==u*stride;
        assert(Packed187::end(p,p,w,w,r,w)==(valid?unsigned(r+w):0));
        assert(!Packed187::end(p,p+1,w,w,r,w) && !Packed187::end(p,p,w,w+1,r,w) && !Packed187::end(p,p,w,w,r,w+1));
        shapes++;
    }
    assert(!Packed187::end(8,8,4,4,INT_MAX,4));
    assert(!Packed187::end(8,8,4,4,INT_MIN,4));
    for(int n:{2,3,4})for(int w:{1,2,4})if(n*w<=8)
    for(long a:{1L,509L,512L,513L,16384L,40000L,65536L,long(cap183::logical-w+1)})
    for(long b:{1L,509L,512L,513L,16384L,40000L,65536L,long(cap183::logical-w+1)}) {
        m.run(n,w,a,b);++ntests;
        if(w!=1){reverse(m.owner79,m.owner79+n);m.run(n,w,a,b);++ntests;reverse(m.owner79,m.owner79+n);}
    }
    expect([&]{m.run(2,4,1,cap183::logical);},"154 needs bounded scratch");
    expect([&]{m.run(3,3,1,1000);},"187 packed attention shape");
    m.borrowed95.limit=1;expect([&]{m.run(2,4,1,8000);},"187 packed index state");m.borrowed95.limit=0;
    m.span98.limit=1;expect([&]{m.run(2,4,1,8000);},"187 packed index state");m.span98.limit=0;
    m.qs[0].ordered=false;expect([&]{m.run(2,4,1,8000);},"187 packed scratch layout");m.qs[0].ordered=true;
    m.scm[0][4].score--;expect([&]{m.run(2,4,1,8000);},"187 packed scratch layout");m.scm[0][4].score++;
    m.scm[0][6].cand--;expect([&]{m.run(4,2,1,8000);},"187 packed scratch layout");m.scm[0][6].cand++;
    m.packed78=0;m.mt_n=4;m.px_tok=4;m.mlen[0][0][4]=4100;
    expect([&]{m.tpm_index(20,0,0,false,0);},"154 needs bounded scratch");
    cout<<ntests<<" packed loop cases, "<<shapes<<" shape tuples, 8 invalid states rejected\n";
#endif
}
