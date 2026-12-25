// CPU transfer model of the 173 host launch path. Verifies region geometry,
// remote plane preservation and tag checking. Not a SYCL or timing test.
#include "order265.hpp"
#include "x1_plan173.hpp"
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <variant>
#include <vector>
#include <memory>
#include <algorithm>
#define OWN_LAB_X1173
using ze_command_list_handle_t=int;
struct ze_copy_region_t {unsigned x,y,z,w,h,d;};
namespace sycl {
enum class backend {ext_oneapi_level_zero};
struct queue {
    void wait_and_throw(){}
    struct result {void wait_and_throw(){}};
    template<class P> void fill(P p,unsigned v,int n){std::fill_n(p,n,v);}
    result memcpy(void *d,const void *s,size_t n){std::memcpy(d,s,n);return {};}
    template<class F> void single_task(F f){f();}
};
template<backend> std::variant<int> get_native(queue&){return 6;}
}
namespace tp8 {
struct XchgP8 {
    unsigned me,off,stride,rows,lo,hi,seq,spin;
    bool protect;
    struct A {
        unsigned &v;
        explicit A(unsigned &x):v(x){}
        unsigned exchange(unsigned x){auto y=v;v=x;return y;}
    };
};
constexpr int poison=53;
void submit(sycl::queue &,XchgP8 x,float *const *,unsigned *){assert(!x.rows);}
}
static int signals,waits,joins,tags,regions,combines;
static int published,consumed;
int zeCommandListAppendBarrier(int q,int e,int n,void *events){
    assert(q==6 && e==2 && !n && !events && signals==published);
    ++signals;
    return 0;
}
int zeCommandListAppendBarrier(int q,std::nullptr_t,int n,void *events){
    assert(!n && !events);
    if(q==4) {
        assert(published+1==signals && combines==signals*7 && tags==published*7);
        ++published;
    }else{
        assert(q==6 && consumed+1==joins && tags==published*7);
        ++consumed;
    }
    return 0;
}
int zeCommandListAppendWaitOnEvents(int q,int n,int *e){assert(q==4 && n==1 && *e==2);++waits;return 0;}
int zeCommandListHostSynchronize(int q,unsigned long long n){assert(q==4 && n);++joins;return 0;}
int zeCommandListAppendMemoryCopyRegion(int q,void *dst,const ze_copy_region_t *a,unsigned dp,unsigned ds,
     const void *src,const ze_copy_region_t *b,unsigned sp,unsigned ss,void *,int n,void *){
    assert(q==4 && !n && a==b && dp==sp && ds==ss && ds==dp*a->h && a->d==1);
    assert(!a->x && !a->y && !a->z && (a->w==4096 || a->w==512));
    for(unsigned j=0;j<a->h;++j)std::memcpy(static_cast<char*>(dst)+j*dp,static_cast<const char*>(src)+j*sp,a->w);
    ++regions;
    return 0;
}
int zeCommandListAppendMemoryCopy(int q,void *dst,const void *src,size_t bytes,void *,int n,void *){
    assert(q==4 && !n && (bytes==64 || bytes==2048));
    std::memcpy(dst,src,bytes);
    if(bytes==64)++tags;else ++combines;
    return 0;
}
struct Mock {
    enum {TILES=8, PX_X1=0, plane146=256*24,source115=960,tags115=704,
          xoaM=1024, xobM=xoaM+8192*256,xactM=xobM+5120*256,
          xengM=xactM+7*2304*256,initialBase=xengM+128, extent=initialBase+18*plane146+1};
    unsigned base146=initialBase;
    struct {unsigned ototal=8192;} g;
    struct {bool wire85=false;} o;
    struct {int slot=0,pass=1;} range36;
    struct {int copy=4,compute=6,pool=1,produced[3000];unsigned issued=0,joined=0;} copy115[8];
    struct {unsigned armed=0;} ow146[8];
    struct {bool live=false;} un37[8];
    struct {bool armed=false;} pipe48[8];
    struct {int raw=0;} group_run[8];
    struct Layout{unsigned oa0[8],oa1[8];} h;
    struct {float *p[8][8];} direct;
    std::vector<float> memory[8];
    float *xarena[8]{};
    unsigned err[8][4]{},*xerr[8]{},xseq[8]{};
    sycl::queue qs[8];
    long request115=1040;
    int mt_n=256;
    unsigned span120=0;
    long pos=0;
    uint64_t ticks=0;
    int xp_oa_m(unsigned)const{return 0;}
    bool owned146(bool)const{return true;}
    bool active146()const{return true;}
    unsigned count119()const{return 1800;}
    unsigned spans120()const{return 4;}
    const Layout &lay_m(int)const{return h;}
    uint64_t stamp(){return ++ticks;}
    void check115(int status,const char*){assert(!status);}
    void require115(bool b,const char *){assert(b);}
    void xsite(unsigned c,int site,unsigned off,unsigned stride,unsigned m,unsigned low,unsigned high,int part){
        assert(!site && !part);
        tp8::XchgP8 op{c,off,stride,m,low,high,++xseq[c],0,false};
        push173(c,op,ow146[c].armed);
        ow146[c].armed=0;
    }
#include "x1173.inc"
    Mock(){
        for(int d=0;d<8;++d){
            h.oa0[d]=d*1024;h.oa1[d]=h.oa0[d]+1024;
            memory[d].resize(extent);
            xarena[d]=memory[d].data();
            for(auto &s:direct.p)s[d]=xarena[d];
            xerr[d]=err[d];
            std::fill_n(copy115[d].produced,3000,2);
        }
    }
    void test(int j,bool tamper){
        phase173={j+1,x1_173::phaseA};
        range36.slot=j+1;
        const auto oa=which173(j), mix=mix173(j);
        for(int c=0;c<8;++c){
            float *p=xarena[c];
            std::fill_n(p+oa,8192*256,0);
            std::fill_n(p+mix,plane146,0);
            for(unsigned r=0;r<256;++r)
                std::fill_n(p+oa+8192*r+1024*c,1024,1+r*8+c);
            for(unsigned t=0;t<2;++t)std::fill_n(p+mix+t*1024+128*c,128,3000+t*8+c);
            std::fill_n(p+mix+2048+512*c,512,4000+c);
        }
        for(int c=0;c<8;++c)start173(c,3);
        if(tamper)reinterpret_cast<unsigned*>(xarena[2])[tags115+16*7+15]^=1;
        for(int c=0;c<8;++c){
            join173(c);
            const auto *p=xarena[c];
            for(unsigned i=0;i<8192*256;++i)assert(p[oa+i]==1+i/1024);
            for(unsigned i=0;i<2048;++i)assert(p[mix+i]==3000+i/128);
            for(unsigned i=0;i<4096;++i)assert(p[mix+2048+i]==4000+i/512);
            assert(bool(err[c][0])==(tamper && c==2));
        }
    }
};
int main(){
    auto m=std::make_unique<Mock>();
    m->test(0,false);
    m->test(1,false);
    m->test(2,true);
    assert(published==24 && consumed==24 && signals==24 && waits==24 && joins==24 && tags==168 && regions==336 && combines==168);
    puts("173 both transfer planes, 56 peers, detected corrupted final tag");
}
