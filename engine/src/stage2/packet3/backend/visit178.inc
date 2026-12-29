#ifdef OWN_LAB_X2178
// In the joined path a single host visit binds A. Only this rank accesses
// its own producer views between the two gang joins. A has already
// submitted all attention readers before any local B/C rebind.
struct alignas(64) Local178 {
    x2_178::Track t;
    x2_178::ExtraOB ob;
    int slot=-1;
    unsigned groups=0,visits=0,copies=0,joined=0,checks=0,rebinds=0;
    uint64_t payload=0;
} ex178[TILES]{};
std::vector<uint32_t> ref178[15*16];
#ifdef OWN_LAB_FF179
bool joined178()const{return (
#ifdef OWN_LAB_JOINT182
matrix165::joint182(request115)
#else
matrix165::candidate177(request115)
#endif
) && OWN_LAB_SCHEDULE179>=1;}
#else
bool joined178()const{return request115==1080 || request115==1040 || request115==1050;}
#endif
#ifdef OWN_LAB_FF179
bool dual178()const{return (
#ifdef OWN_LAB_JOINT182
matrix165::joint182(request115)
#else
matrix165::candidate177(request115)
#endif
) && OWN_LAB_SCHEDULE179>=2;}
#else
bool dual178()const{return request115==1080 || request115==1050;}
#endif
bool carry178(int c)const{return dual178() && ex178[c].t.pending>=0;}
int slot178(int c)const{return ex178[c].slot>=0?ex178[c].slot:range36.slot;}
long pos178(int c)const{return pos+256L*(slot178(c)-range36.slot);}
unsigned offset178(int c,bool ff)const {
    const int s=slot178(c);
    if(ex178[c].slot<0)return off146(ff);
    if(!base146 || s<0 || s>=phase173.slot || phase173.slot>=16)
        throw std::runtime_error("178 unbound mix");
    return ff?base146+unsigned(s+1)*plane146:mix173(s);
}
void proof178(int c,int l,const float *ob) {
    if((request115!=1070 && request115!=1080) || !active146() || !x1_173::selected(l) ||
#ifdef OWN_LAB_CAP183
       span120!=serve184::sample186(request115) || (request115==1070 && c))return;
    if(mt_n!=256 || ob!=xarena[c]+xobM || pos178(c)!=start171(span120)+256*slot178(c) ||
#else
       span120!=2 || (request115==1070 && c))return;
    if(mt_n!=256 || ob!=xarena[c]+xobM || pos178(c)!=8192+256*slot178(c) ||
#endif
       (request115==1080 && (!phase173.half || ex178[c].t.pending!=-1)))
        throw std::runtime_error("178 OB comparison phase");
    auto &ref=ref178[x1_173::layer_index(l)*16+slot178(c)];
    std::vector<uint32_t> data(256*5120);
    qs[c].wait_and_throw();
    // Stress a slow receiver only in the synthetic reference comparison.
    // The rank varies by layer. This never runs on measured/served inputs.
    if(request115==1080 && slot178(c)==13 && c==((l+178)%8))
        std::this_thread::sleep_for(std::chrono::milliseconds(6));
    qs[c].memcpy(data.data(),ob,data.size()*4).wait_and_throw();
    if(request115==1070){
        if(!ref.empty())throw std::runtime_error("178 stale OB");
        ref=std::move(data);
    }else if(data!=ref){
        if(ref.size()!=data.size())throw std::runtime_error("OB reference size");
        std::vector<uint32_t> again(data.size());
        qs[c].wait_and_throw();
        qs[c].memcpy(again.data(),ob,data.size()*4).wait_and_throw();
        size_t delta=0,changed=0,second=0;
        for(size_t i=0;i<data.size();++i){
            delta+=data[i]!=ref[i];
            changed+=data[i]!=again[i];
            second+=again[i]!=ref[i];
        }
        std::fprintf(stderr,"proof178 drift rank=%d layer=%d slot=%d delta=%zu unstable=%zu second=%zu\n",
                     c,l,slot178(c),delta,changed,second);
        throw std::runtime_error("178 OB drift");
    }
    ++ex178[c].checks;
}
void check178(int c,int slot,float *cur,act_t *stream)const{
    const auto &u=un37[c];
    if(!u.bound || !cur || !stream || strm[c]!=stream || !u.slots[slot].xn)
        throw std::runtime_error("178 lost binding");
    const auto &v=u.slots[slot];
    for(int t=0;t<256;++t){
        const auto &b=scm[c][t];
        if(b.xn!=v.xn+size_t(t)*5120 || b.ids!=u.ids+slot*1536+t*6 ||
           b.pre_f!=v.pre+4*t || b.post_f!=v.post+4*t || b.comb_f!=v.comb+16*t ||
           b.prob!=v.prob+6*t || b.cur_pre!=cur+4*t || b.ob!=xarena[c]+xobM+5120*t)
            throw std::runtime_error("178 stale pointer");
    }
}
template<class F> void local178(int c,int slot,F f){
    auto &z=ex178[c];
    const int a=range36.slot;
    if(slot<0 || slot>a || a>=16 || z.slot!=-1 || phase173.slot!=a || !un37[c].bound ||
       !span98.limit || borrowed95.limit || !arena83.holds(span98) || virtual81>=0 ||
       !active146() || range36.pass!=1 || !x1_173::selected(range36.begin))
        throw std::runtime_error("178 rebind");
    if(slot==a){
        if(!phase173.direct())throw std::runtime_error("178 direct slot");
        f();
        return;
    }
    // A occupies the native stream. The original slot zero stream and
    // cur_pre pointers are parked in A's carry. No list, length or KV
    // reader occurs in B or C, so those views remain bound to A.
    auto &carry=carry36[c][(slot?slot:a)-1];
    auto *orig=strm[c];
    auto *cur=scm[c][0].cur_pre;
    if(!carry.stream || !carry.mix || orig==carry.stream || cur==carry.mix)
        throw std::runtime_error("178 aliased carry");
    auto change=[&](int from,int to,act_t *stream,float *pre){
        bind37(c,from);
        if(un37[c].bound)throw std::runtime_error("178 release");
        bind37(c,to);
        strm[c]=stream;
        for(int t=0;t<256;++t)scm[c][t].cur_pre=pre+4*t;
        check178(c,to,pre,stream);
    };
    z.slot=slot;
    change(a,slot,carry.stream,carry.mix);
    f();
    change(slot,a,orig,cur);
    z.slot=-1;
    ++z.rebinds;
}
#endif
#ifdef OWN_LAB_X2178
void visit178(int c,int l) {
    auto &z=ex178[c];
    auto &x=ex173[c].count;
    auto &u=un37[c];
#ifdef OWN_LAB_CAP183
    const unsigned ord=x1_173::ordinal(ordinal184(),l);
#else
    const unsigned ord=x1_173::ordinal(span120,l);
#endif
    const int visit=phase173.direct()?16:phase173.slot;
    const bool dual=dual178();
    const auto plan=x2_178::at(visit,dual);
    if(z.slot>=0 || z.groups!=ord || !u.bound || u.live || u.next>15 ||
       (visit<16 && phase173.half!=x1_173::phaseA) || phase173.copy()!=plan.send1 ||
       plan.direct1!=phase173.direct() || !qs[c].is_in_order())
        throw std::runtime_error("178 visit");
    z.t.start(visit,dual,u.next);
    auto half=[&](int j,unsigned half){
        if(x.halves<32*ord || x.halves>=32*(ord+1) || x.direct!=ord || x.joined!=x.sent)
            throw std::runtime_error("178 half bounds");
        auto next=x1_173::at(x.halves-32*ord);
        if(next.slot!=j || next.half!=half)throw std::runtime_error("178 half mismatch");
        ++x.halves;
    };
    if(plan.a>=0){
        half(plan.a,x1_173::phaseA);
        if(plan.send2>=0)z.t.push(plan.send2);
        if(plan.send1>=0)start173(c,l);
        tpm_layer(l,c,PX_P0A|PX_P0B|PX_P1|PX_P1B);
        if(plan.send1>=0)join173(c);
        if(plan.send2>=0){
            if(z.copies!=z.joined+1)throw std::runtime_error("178 OB coverage");
            z.t.join(plan.send2);
            z.ob.receive(xobM,xseq[c],plan.send2);
            ++z.joined;
        }
    }
    if(plan.c>=0){
        local178(c,plan.c,[&]{tpm_layer(l,c,PX_P3A);});
        z.t.afterC(plan.c,u.next);
    }
    if(plan.b>=0){
        half(plan.b,x1_173::phaseB);
        if(plan.direct1) {
#ifdef OWN_LAB_CAP183
            x.last(ordinal184(),l);
#else
            x.last(span120,l);
#endif
            const auto &h=lay_m(256);
            arm146(c,false);
            xsite(c,PX_X1,which173(15),g.ototal,256,h.oa0[c],h.oa1[c],xp_oa_m(256));
        }
        z.t.beforeB(plan.b,plan.direct2);
        local178(c,plan.b,[&]{tpm_layer(l,c,PX_P2A|PX_P2B|(plan.direct2?unsigned(PX_P3A):0u));});
        if(plan.direct2)z.t.afterC(plan.b,u.next);
    }
    if(plan.send2>=0)z.ob.end(plan.send2);
    ++z.visits;
    if(visit==16){
        z.t.close(dual);
        ++z.groups;
        z.t=x2_178::Track{};
    }
    if(z.slot!=-1 || z.copies!=z.joined)throw std::runtime_error("178 unfinished local visit");
}
void finish178(){
    for(int c=0;c<8;++c){
        auto &z=ex178[c];
#ifdef OWN_LAB_CAP183
        const unsigned n=joined178()?completed184()*15:0;
#else
        const unsigned n=joined178()?spans120()*15:0;
#endif
        const unsigned proof=request115==1080 || (request115==1070 && !c)?240:0;
        if(z.groups!=n || z.visits!=17*n || z.rebinds!=(dual178()?29:15)*n ||
           z.copies!=z.joined || z.joined!=(dual178()?14:0)*n || z.checks!=proof ||
           z.slot!=-1 || z.t.pending!=-1 || z.t.next || z.payload!=uint64_t(z.copies)*7*256*640*
#ifdef OWN_LAB_APPROX276
             (half276(16)?2:4))
#else
             4)
#endif

            throw std::runtime_error("178 incomplete schedule");
        std::fprintf(stderr,"x2178 arm=%ld card=%d groups=%u visits=%u local=%u joined=%u checks=%u bytes=%llu\n",
                    request115,c,z.groups,z.visits,z.rebinds,z.joined,z.checks,(unsigned long long)z.payload);
        z.ob.verify(dual178()?n:0);
        if(z.ob.reads)std::fprintf(stderr,"ob-ready phase=2 card=%d carried=%u waits=%u\n",c,z.ob.reads,z.ob.waits);
        z=Local178{};
    }
    for(auto &v:ref178){
        if(bool(request115==1070 || request115==1080)==v.empty())
            throw std::runtime_error("178 reference lifetime");
        if(request115==1080)std::vector<uint32_t>().swap(v);
    }
}
#endif
