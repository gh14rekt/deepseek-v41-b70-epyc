#include "owner176.hpp"
#include <cassert>
#include <cstdio>
#include <cstring>
#include <vector>
#define OWN_LAB_OWNERS176 1
constexpr int TILES=8,XSPIN=32,XP_ENG=3;
namespace sycl {
template<int>struct id{size_t i;size_t operator[](int)const{return i;}};
template<int>struct range{size_t n;explicit range(size_t n):n(n){}};
}
namespace ops41sycl {
constexpr bool g_eng_ff=true;
struct EngramGateP {int h;};
struct EngPacket176 {EngramGateP k;size_t ks;};
}
struct Queue {
    bool is_in_order()const{return true;}
    Queue &memcpy(void *a,const void *b,size_t n){std::memcpy(a,b,n);return *this;}
    void wait_and_throw(){}
    template<class F> void parallel_for(sycl::range<1> r,F f){
        for(size_t i=0;i<r.n;++i)f(sycl::id<1>{i});
    }
};
static float word(unsigned i){return float((i*37u+59u)%131u)*0.125f;}
namespace tp8 {
struct XchgP8 {unsigned me,off,stride,rows,lo,hi,seq,spin;bool protect;};
void route176(Queue &,XchgP8 x,float **,int *,unsigned off,size_t w) {
    owner176::geometry(x.me,x.off,x.stride,x.rows,x.lo,x.hi,x.seq,x.protect,off,w);
}
void rotate(Queue &,XchgP8 x,float **ptr,int *) {
    using namespace owner176;
    assert(x.me<8 && x.rows==1 && x.lo==x.me*panel && x.hi==x.lo+panel &&
           x.stride==m*packet && x.seq && !x.protect);
    auto *base=ptr[x.me]+x.off;
    for(unsigned i=0;i<m*packet;++i) {
        if(i>=x.lo && i<x.hi)assert(base[i]==word(i));
        else base[i]=word(i);
    }
}
}
struct Test {
    struct {int pass=0,begin=0,end=2;bool prefix()const{return pass==0;}}range36;
    struct {int tp=8,xchgp8=3;bool eng_split=true,eng_late=true;}o;
    struct {int h=5120;}g;
    struct {unsigned begin=16,end=32,last=100,rotations=0,n=0,families[7]{};size_t bytes=0;}xp8[8];
    struct {bool armed=false;}pipe48[8],ow146[8];
    struct {size_t words=0;}hold168[8];
    struct {size_t exchanges=0;}stats[8];
    struct {float *p[8][8]{};size_t words=1u<<25;}direct;
    Queue qs[8];
    unsigned xactM=128,xengM=1u<<22,base146=1u<<25,base147=base146+512;
    float *xarena[8]{};
    int te0[8]{},te1[8]{},*xerr[8]{};
    uint32_t xseq[8]{};
    int mt_n=256,pos=0;
    long request115=1040;
    bool mt_small=true,mt_heads=false,px_run[8]{};
    bool active146()const{return true;}
    bool split168()const{return true;}
    bool bcs_blk()const{return false;}
    int first36()const{return 2;}
    unsigned spans120()const{return 4;}
    float *expected=nullptr;
    const float *input=nullptr;
    template<unsigned S>void launch_wgl(int c,unsigned n,int wg,ops41sycl::EngPacket176 k,
                float *str,const float *rows,const float *gate,float *mine) {
        using namespace owner176;
        static_assert(S==130);
        assert(n==128 && wg==512 && gate && k.k.h==5120 && str==expected+r*4*c*h);
        assert(rows==input+(k.ks==2*w?r*c*2*w:0));
        assert(mine==xarena[c]+xactM+panel*c);
        for(unsigned i=0;i<panel;++i)mine[i]=word(c*panel+i);
    }
#include "owners176.inc"
};
int main(){
    using namespace owner176;
    Test t;
    std::vector<float> arena(128+m*packet),str(m*4*h),rows(slab);
    const float dummy[4]={};
    t.input=rows.data();t.expected=str.data();
    unsigned failures=0;
    auto bad=[&](auto f){try{f();assert(false);}catch(const std::runtime_error&){++failures;}};
    for(int c=0;c<8;++c){
        t.pos=0;t.range36={};
        t.te0[c]=c*k;t.te1[c]=t.te0[c]+k;
        t.direct.p[c][c]=t.xarena[c]=arena.data();t.xseq[c]=100;
        t.ow146[c].armed=true;
        bad([&]{t.exchange176(c,-1);});
        t.ow146[c].armed=false;t.pipe48[c].armed=true;
        bad([&]{t.exchange176(c,-1);});
        t.pipe48[c].armed=false;t.xseq[c]=99;
        bad([&]{t.exchange176(c,-1);});
        t.xseq[c]=100;
        assert(t.exchange176(c,-1)==101);
        for(int layer:{1,14}){
            std::fill(str.begin(),str.end(),-1.0f);
            std::fill(arena.begin(),arena.end(),-2.0f);
            if(layer==14) {
                t.range36={1,14,15};
                // Simulate the remaining prefix slots and intervening exchanges.
                t.owners176[c].n.left=t.owners176[c].n.route=16;
                t.xp8[c].begin=16;t.xp8[c].end=32;
            }
            t.apply176(c,layer,str.data(),rows.data(),layer==1?2*w:w,dummy);
            for(unsigned i=0;i<str.size();i++) {
                auto p=i/(4*h)*packet;
                assert(str[i]==-1.0f+word(p+(i/h)%4)*word(p+4+i%h));
            }
            for(unsigned i=0;i<t.xactM;++i)assert(arena[i]==-2.0f);
        }
        assert(t.xp8[c].n==3 && t.xp8[c].bytes==routebytes+2*gatebytes &&
               t.xseq[c]==103 && t.stats[c].exchanges==3 && t.xp8[c].families[3]==3);
    }
    assert(failures==24);
    std::printf("owner176 gate update checked %zu words, %u rejects\n",str.size()*16,failures);
}
