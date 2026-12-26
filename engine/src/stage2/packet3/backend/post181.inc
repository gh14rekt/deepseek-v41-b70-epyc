#ifdef OWN_LAB_POST181
// Resident FFN posts can forward their collapse in the slack left by
// 176. The ledger binds each physical slot to the exact next layer.
struct alignas(64) Local181 {
    post181::Ledger ledger;
    unsigned skipped=0,guards=0,proofs=0;
} forward181[TILES]{};
#ifdef OWN_LAB_JOINT182
static_assert(OWN_LAB_COLLAPSE182>=0 && OWN_LAB_COLLAPSE182<=2);
bool omit181()const{return OWN_LAB_COLLAPSE182==1 && matrix165::joint182(request115);}
bool keep181()const{return OWN_LAB_COLLAPSE182==2 && matrix165::joint182(request115);}
#else
bool omit181()const{return request115==1040;}
bool keep181()const{return request115==1050 || request115==1080;}
#endif
bool trial181(int l)const{
#ifdef OWN_LAB_CAP183
    return active36 && width171()==16 && (omit181() || keep181()) && post181::saves(l);
#else
    return active36 && (omit181() || keep181()) && post181::saves(l);
#endif
}
void ready181(int c,int l,int s,int phase)const{
    if(!on176() || !active146() || !split168() || first36()!=2 || !skip_head ||
       !span98.limit || borrowed95.limit || !o.resident60 || !un37[c].bound ||
       s<0 || s>=16 || (s!=range36.slot && !(phase==2 && live179() && s+1==range36.slot)
#ifdef OWN_LAB_WAVE275
        && !(phase==2 && live275() && s<range36.slot && s+2>=range36.slot)
#endif
       ) ||
       !un37[c].pool[0] || !un37[c].pool[1] || !un37[c].pool[2] ||
       range36.pass!=phase || range36.begin!=l || range36.end!=l+1 ||
       sizeof(act_t)!=4 || g.h!=5120 || !mt_small || !post_pre_ok() ||
       !qs[c].is_in_order() || mt_heads || dr_step || packed78)
        throw std::runtime_error("181 invalid layer binding");
}
act_t *dst181(int c,int s){
    auto r=post181::slice(s);
    auto p=un37[c].pool[r.pool]+r.begin;
    if(reinterpret_cast<uintptr_t>(p)%post181::guard || r.end>240ull*cold_bytes)
        throw std::runtime_error("181 address");
    return reinterpret_cast<act_t*>(p);
}
unsigned *status181(int c){
    // One unused page between the end of 176's upper guard and our first guard.
    constexpr auto a=post181::slice(0);
    static_assert(a.pool==1 && a.before-post181::guard==post181::owned+2*post181::guard);
    return reinterpret_cast<unsigned*>(un37[c].pool[1]+a.before-post181::guard);
}
void guards181(int c,bool init){
    auto *p0=un37[c].pool[0],*p1=un37[c].pool[1],*p2=un37[c].pool[2];
    auto *err=status181(c);
    constexpr unsigned page=post181::guard/4;
    const unsigned tag=0x5f4a5200u+span120;
    qs[c].parallel_for(sycl::range<1>(page),[=](sycl::id<1> id){
        unsigned i=id[0],bad=0;
        for(unsigned s=0;s<16;++s){
            const auto group=s/7;
            auto off=(group==2?168u*retained168::row:0u)+(s%7)*retained168::stride+
                     post181::owned+3*post181::guard;
            auto *before=reinterpret_cast<unsigned*>((group==2?p0:group==0?p1:p2)+off);
            auto *after=before+page+post181::elements;
            if(init){before[i]=tag;after[i]=~tag;}
            else bad|=(before[i]^tag)|(after[i]^~tag);
        }
        if(init)err[i]=0;
        else err[i]|=bad;
    });
    if(!init){
        unsigned words[page];
        qs[c].memcpy(words,err,sizeof words).wait_and_throw();
        for(auto w:words)if(w)throw std::runtime_error("181 guard or collapse drift");
        ++forward181[c].guards;
    }
}
act_t *send181(int c,int l,int s,bool &pp,act_t *x){
    if(!trial181(l))return x;
    ready181(c,l,s,2);
    if(!pp || !x)throw std::runtime_error("181 missing native collapse");
    auto &v=forward181[c];
#ifdef OWN_LAB_CAP183
    v.ledger.push(ordinal184(),l,s);
#else
    v.ledger.push(span120,l,s);
#endif
    if(omit181()){
        pp=false;
        ++v.skipped;
        return x;
    }
    if(l==2 && s==0)guards181(c,true);
    auto out=dst181(c,s);
    if(out==x)throw std::runtime_error("181 native alias");
    return out;
}
act_t *receive181(int c,int l,const Scratch &b){
    if(!trial181(l-1))return b.x;
    const int s=range36.slot;
    ready181(c,l,s,1);
    auto &v=forward181[c];
#ifdef OWN_LAB_CAP183
    if(mx_ready[c] || slot178(c)!=s || pos!=start171(span120)+s*256)
        throw std::runtime_error("181 stale collapse");
    v.ledger.pull(ordinal184(),l,s);
#else
    if(mx_ready[c] || slot178(c)!=s || pos!=long(span120)*4096+s*256)
        throw std::runtime_error("181 stale collapse");
    v.ledger.pull(span120,l,s);
#endif
    if(omit181())return b.x;
    auto *input=dst181(c,s);
    if(request115==1080){
        // Recreate every discarded next-layer collapse inside the excluded
        // proof, compare its raw words, and reduce on the device.
        launch(c,post181::elements,32,ops41sycl::HcPreAM<Act>{g.h,256,20480,4,5120},
               (const act_t*)strm[c],(const float*)b.cur_pre,b.x);
        auto *current=reinterpret_cast<const unsigned*>(b.x);
        auto *stored=reinterpret_cast<const unsigned*>(input);
        auto *err=status181(c);
        qs[c].parallel_for(sycl::range<1>(1024),[=](sycl::id<1> id){
            unsigned i=id[0],bad=0;
            for(unsigned j=i;j<post181::elements;j+=1024)bad|=current[j]^stored[j];
            err[i]|=bad;
        });
        ++v.proofs;
    }
    if(l==19 && s==15)guards181(c,false);
    return input;
}
void finish181(){
    for(int c=0;c<8;++c){
        auto &v=forward181[c];
#ifdef OWN_LAB_CAP183
        const unsigned n=omit181() || keep181()?completed184():0;
#else
        const unsigned n=omit181() || keep181()?spans120():0;
#endif
        v.ledger.check(n);
        if(v.skipped!=(omit181()?n*256:0) || v.guards!=(keep181()?n:0) ||
           v.proofs!=(keep181() && request115==1080?256*n:0))
            throw std::runtime_error("181 coverage");
        std::fprintf(stderr,"post181 arm=%ld card=%d post=%u used=%u omitted=%u guards=%u proofs=%u\n",
                     request115,c,v.ledger.sent,v.ledger.used,v.skipped,v.guards,v.proofs);
        v=Local181{};
    }
}
#endif
