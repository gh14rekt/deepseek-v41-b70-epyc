#ifndef OWN_LAB_TOKEN159
#error mhc162 requires the 159 verifier
#endif
#include "mhc162_plan.inc"
Mhc162 mhc162[TILES]{};
bool on162() const {
    return borrowed95.limit && !dr_step && mt_heads && !active36 &&
           Mhc162::width(unsigned(mt_n)) && Mhc162::enabled(request115);
}
unsigned off162(bool f) const {return base146+unsigned(f)*plane146;}
double *partial162(int c) {
    return reinterpret_cast<double*>(xarena[c]+base146+2*plane146);
}
unsigned *errors162(int c) {
    return reinterpret_cast<unsigned*>(xarena[c]+base146+n146);
}
void begin162(long rid) {
    static_assert(plane146>=8*25*8*2 && n146>=3*plane146);
    if(request115!=rid || !Token159::selected(rid) || o.mt_dsplit || o.prt || o.wire85 ||
       !base146 || base146%16 || size_t(base146)+extra146>base147 ||
       !mt_small || !mt_fin_qb || mt_skdots!=8 || !route104 || graph103)
        throw std::runtime_error("162 setup");
    for(int c=0;c<8;c++) {
        mhc162[c]=Mhc162{};
        if(Mhc162::proof(rid))qs[c].memset(errors162(c),0,192*sizeof(unsigned)).wait_and_throw();
    }
}
// Proof runs additionally finish the ordinary full dots on the original
// local buffers. The candidate always rides the original fused kernel.
void finish162(int c,bool f,ops41sycl::TokRows<ops41sycl::HcFinishRows> &r) {
    auto &v=mhc162[c];
    if(r.m!=v.m || !r.r.d || !r.r.pre || !r.r.post || !r.r.comb)
        throw std::runtime_error("162 finish shape");
    v.finish(f);
    if(Mhc162::proof(request115))rows_launch(c,r);
    auto *p=xarena[c]+off162(f);
    r.m=unsigned(c)<v.m;
    r.r.d=partial162(c);
    r.r.pre=p+4*c;
    r.r.post=p+1024+4*c;
    r.r.comb=p+2048+16*c;
}
void post162(int c,bool f,const float *pre,const float *post,const float *comb) {
    auto &v=mhc162[c];
    const unsigned w=v.m;
    const bool check=Mhc162::proof(request115);
    v.consume(f,check);
    if(!check)return;
    const float *got=xarena[c]+off162(f);
    unsigned *bad=errors162(c);
    qs[c].parallel_for(sycl::range<1>(w*24),[=](sycl::id<1> id){
        const unsigned k=id[0],j=k%24,t=k/24;
        const unsigned at=j<4?t*4+j:j<8?1024+t*4+j-4:2048+16*t+j-8;
        const float ref=j<4?pre[t*4+j]:j<8?post[t*4+j-4]:comb[16*t+j-8];
        bad[k]|=sycl::bit_cast<unsigned>(ref)^sycl::bit_cast<unsigned>(got[at]);
    });
}
void end162(long rid) {
    for(int c=0;c<8;++c){
        auto &v=mhc162[c];
        const auto &t=tokens159[c];
        const unsigned ref[4]={t.total(0),t.total(1),t.total(2),t.total(3)};
        v.audit(c,rid,ref);
        if(Mhc162::proof(rid)){
            unsigned err[192];
            qs[c].memcpy(err,errors162(c),sizeof err).wait_and_throw();
            for(auto e:err)if(e)throw std::runtime_error("162 finish mismatch");
        }
        std::fprintf(stderr,"mhc162 rid=%ld card=%d norms=%u local=%u sends=%u keeps=%u checks=%u bytes=%zu\n",
            rid,c,v.norms,v.local,v.sends,v.keeps,v.checks,size_t(v.local)*96*7);
    }
}
